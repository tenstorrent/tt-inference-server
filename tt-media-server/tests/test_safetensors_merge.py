# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Unit tests for safetensors LoRA merging (`utils.safetensors_merge`) and fallback
routing / revision pinning in `utils.adapter_merge_utils`.

The NumPy-backed tests run under the standard test suite (with `conftest.py` mocks).
The `peft` parity tests at the bottom require real `torch`, `transformers`, and `peft`:

    python -m pytest --noconftest tests/test_safetensors_merge.py
"""

import json
import math
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

try:
    import peft
    import torch
    import transformers

    _HAS_REAL_PEFT = all(
        isinstance(getattr(m, "__file__", None), str)
        for m in (torch, transformers, peft)
    )
except ImportError:
    _HAS_REAL_PEFT = False

_NEEDS_REAL_PEFT = pytest.mark.skipif(
    not _HAS_REAL_PEFT,
    reason="needs the real torch, transformers and peft",
)


class _FakeTensor:
    """Minimal NumPy-backed tensor implementing the ops `safetensors_merge` calls."""

    def __init__(self, array: np.ndarray):
        self._arr = np.asarray(array)

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return self._arr.dtype

    @property
    def T(self):
        return _FakeTensor(self._arr.T)

    def float(self):
        return _FakeTensor(self._arr.astype(np.float32))

    def to(self, dtype):
        return _FakeTensor(self._arr.astype(dtype))

    def __matmul__(self, other):
        return _FakeTensor(self._arr @ other._arr)

    def __mul__(self, scalar):
        return _FakeTensor(self._arr * scalar)

    def __add__(self, other):
        return _FakeTensor(self._arr + other._arr)


def _install_fake_safetensors(monkeypatch, store: dict):
    """Stub `safetensors` and `safetensors.torch` backed by an in-memory *store*."""

    class _SafeOpen:
        def __init__(self, path, framework="pt"):
            self._entry = store[path]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def metadata(self):
            return self._entry.get("metadata")

        def keys(self):
            return list(self._entry["tensors"].keys())

        def get_tensor(self, name):
            return self._entry["tensors"][name]

    def load_file(path):
        return dict(store[path]["tensors"])

    def save_file(tensors, path, metadata=None):
        store[path] = {"tensors": dict(tensors), "metadata": metadata}
        with open(path, "wb") as handle:
            handle.write(b"fake-safetensors")

    st_mod = types.ModuleType("safetensors")
    st_mod.safe_open = _SafeOpen
    st_torch = types.ModuleType("safetensors.torch")
    st_torch.load_file = load_file
    st_torch.save_file = save_file
    st_mod.torch = st_torch
    monkeypatch.setitem(sys.modules, "safetensors", st_mod)
    monkeypatch.setitem(sys.modules, "safetensors.torch", st_torch)


class TestSafetensorsMergeUnit:
    def _setup_case(
        self,
        tmp_path,
        monkeypatch,
        *,
        use_rslora=False,
        fan_in_fan_out=False,
        sharded=False,
        adapter_config_extra=None,
        adapter_tensors=None,
    ):
        base_dir = tmp_path / "base"
        adapter_dir = tmp_path / "adapter"
        out_dir = tmp_path / "merged"
        base_dir.mkdir(parents=True)
        adapter_dir.mkdir(parents=True)

        w_q = np.arange(12, dtype=np.float16).reshape(4, 3)
        w_other = np.ones((2, 2), dtype=np.float32)
        a = np.full((2, 3), 0.5, dtype=np.float32)
        b = np.full((4, 2), 0.25, dtype=np.float32)
        if fan_in_fan_out:
            w_q = w_q.T.copy()

        store = {}
        if sharded:
            s1 = base_dir / "model-00001-of-00002.safetensors"
            s2 = base_dir / "model-00002-of-00002.safetensors"
            s1.write_bytes(b"s1")
            s2.write_bytes(b"s2")
            (base_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.layers.0.self_attn.q_proj.weight": s1.name,
                            "model.norm.weight": s2.name,
                        }
                    }
                )
            )
            store[str(s1)] = {
                "tensors": {"model.layers.0.self_attn.q_proj.weight": _FakeTensor(w_q)},
                "metadata": {"format": "pt"},
            }
            store[str(s2)] = {
                "tensors": {"model.norm.weight": _FakeTensor(w_other)},
                "metadata": None,
            }
        else:
            s = base_dir / "model.safetensors"
            s.write_bytes(b"s")
            store[str(s)] = {
                "tensors": {
                    "model.layers.0.self_attn.q_proj.weight": _FakeTensor(w_q),
                    "model.norm.weight": _FakeTensor(w_other),
                },
                "metadata": {"format": "pt"},
            }

        # Non-weight files copy over; extra weight files (.safetensors/.bin/.pt/.pth) do not.
        (base_dir / "config.json").write_text(json.dumps({"model_type": "custom"}))
        (base_dir / "consolidated.safetensors").write_bytes(b"extra")
        (base_dir / "pytorch_model.bin").write_bytes(b"legacy")

        cfg = {
            "peft_type": "LORA",
            "r": 2,
            "lora_alpha": 4,
            "use_rslora": use_rslora,
            "fan_in_fan_out": fan_in_fan_out,
        }
        if adapter_config_extra:
            cfg.update(adapter_config_extra)
        (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg))

        if adapter_tensors is None:
            adapter_tensors = {
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": _FakeTensor(
                    a
                ),
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": _FakeTensor(
                    b
                ),
            }
        store[str(adapter_dir / "adapter_model.safetensors")] = {
            "tensors": adapter_tensors
        }
        _install_fake_safetensors(monkeypatch, store)
        return base_dir, adapter_dir, out_dir, store, w_q, a, b

    @pytest.mark.parametrize(
        "use_rslora, fan_in_fan_out, sharded",
        [
            (False, False, False),
            (True, False, False),
            (False, True, True),
        ],
    )
    def test_merges_shards_computes_exact_delta_and_skips_extra_weights(
        self, tmp_path, monkeypatch, use_rslora, fan_in_fan_out, sharded
    ):
        from utils.safetensors_merge import merge_adapter_files

        base_dir, adapter_dir, out_dir, store, w_q, a, b = self._setup_case(
            tmp_path,
            monkeypatch,
            use_rslora=use_rslora,
            fan_in_fan_out=fan_in_fan_out,
            sharded=sharded,
        )
        merge_adapter_files(str(base_dir), str(adapter_dir), str(out_dir))

        scale = 4 / math.sqrt(2) if use_rslora else 4 / 2
        delta = (b @ a) * scale
        if fan_in_fan_out:
            delta = delta.T
        expected = (w_q.astype(np.float32) + delta).astype(w_q.dtype)

        shard_name = (
            "model-00001-of-00002.safetensors" if sharded else "model.safetensors"
        )
        merged = store[str(out_dir / shard_name)]["tensors"]
        np.testing.assert_allclose(
            merged["model.layers.0.self_attn.q_proj.weight"]._arr, expected
        )
        assert (out_dir / "config.json").is_file()
        assert not (out_dir / "consolidated.safetensors").exists()
        assert not (out_dir / "pytorch_model.bin").exists()

    @pytest.mark.parametrize(
        "extra, match",
        [
            ({"peft_type": "IA3"}, "not a LoRA adapter"),
            ({"rank_pattern": {"q_proj": 8}}, "rank_pattern isn't supported"),
            ({"alpha_pattern": {"q_proj": 16}}, "alpha_pattern isn't supported"),
            ({"use_dora": True}, "DoRA adapters aren't supported"),
            ({"r": 0}, "LoRA rank r must be positive"),
        ],
    )
    def test_refuses_unsupported_adapter_configs(
        self, tmp_path, monkeypatch, extra, match
    ):
        from utils.safetensors_merge import merge_adapter_files

        base_dir, adapter_dir, out_dir, *_ = self._setup_case(
            tmp_path, monkeypatch, adapter_config_extra=extra
        )
        with pytest.raises(ValueError, match=match):
            merge_adapter_files(str(base_dir), str(adapter_dir), str(out_dir))

    def test_refuses_invalid_duplicate_incomplete_shape_and_unmatched_tensors(
        self, tmp_path, monkeypatch
    ):
        from utils.safetensors_merge import merge_adapter_files

        # Empty adapter
        b0, a0, o0, *_ = self._setup_case(
            tmp_path / "empty",
            monkeypatch,
            adapter_tensors={},
        )
        with pytest.raises(ValueError, match="holds no LoRA adapter weights"):
            merge_adapter_files(str(b0), str(a0), str(o0))

        # Non-LoRA tensor key
        b1, a1, o1, *_ = self._setup_case(
            tmp_path / "badkey",
            monkeypatch,
            adapter_tensors={"unexpected.weight": _FakeTensor(np.zeros((2, 2)))},
        )
        with pytest.raises(ValueError, match="no LoRA A or B weight"):
            merge_adapter_files(str(b1), str(a1), str(o1))

        # Duplicate prefixed/unprefixed A key
        b2, a2, o2, *_ = self._setup_case(
            tmp_path / "dup",
            monkeypatch,
            adapter_tensors={
                "base_model.model.m.lora_A.weight": _FakeTensor(np.zeros((2, 3))),
                "m.lora_A.weight": _FakeTensor(np.zeros((2, 3))),
                "m.lora_B.weight": _FakeTensor(np.zeros((4, 2))),
            },
        )
        with pytest.raises(ValueError, match="duplicate lora_A"):
            merge_adapter_files(str(b2), str(a2), str(o2))

        # Missing B weight
        b3, a3, o3, *_ = self._setup_case(
            tmp_path / "incomplete",
            monkeypatch,
            adapter_tensors={"m.lora_A.weight": _FakeTensor(np.zeros((2, 3)))},
        )
        with pytest.raises(ValueError, match="lacks A or B"):
            merge_adapter_files(str(b3), str(a3), str(o3))

        # Shape mismatch
        b4, a4, o4, *_ = self._setup_case(
            tmp_path / "shape",
            monkeypatch,
            adapter_tensors={
                "model.layers.0.self_attn.q_proj.lora_A.weight": _FakeTensor(
                    np.zeros((2, 5))
                ),
                "model.layers.0.self_attn.q_proj.lora_B.weight": _FakeTensor(
                    np.zeros((4, 2))
                ),
            },
        )
        with pytest.raises(ValueError, match="the adapter's update is"):
            merge_adapter_files(str(b4), str(a4), str(o4))

        # Unmatched adapter target
        b5, a5, o5, *_ = self._setup_case(
            tmp_path / "unmatched",
            monkeypatch,
            adapter_tensors={
                "model.missing.lora_A.weight": _FakeTensor(np.zeros((2, 3))),
                "model.missing.lora_B.weight": _FakeTensor(np.zeros((4, 2))),
            },
        )
        with pytest.raises(ValueError, match="has no weights"):
            merge_adapter_files(str(b5), str(a5), str(o5))

    def test_refuses_base_dir_without_safetensors(self, tmp_path, monkeypatch):
        from utils.safetensors_merge import merge_adapter_files

        base_dir, adapter_dir, out_dir, *_ = self._setup_case(tmp_path, monkeypatch)
        (base_dir / "model.safetensors").unlink()
        with pytest.raises(FileNotFoundError, match="holds no model.safetensors"):
            merge_adapter_files(str(base_dir), str(adapter_dir), str(out_dir))


class TestAdapterMergeUtilsFallback:
    def test_reads_revision_from_adapter_config(self, tmp_path):
        from utils.adapter_merge_utils import _adapter_revision

        assert _adapter_revision(str(tmp_path)) is None
        (tmp_path / "adapter_config.json").write_text(
            json.dumps({"revision": "rev-abc"})
        )
        assert _adapter_revision(str(tmp_path)) == "rev-abc"
        (tmp_path / "adapter_config.json").write_text(json.dumps({"revision": "  "}))
        assert _adapter_revision(str(tmp_path)) is None

    def test_transformers_builds_checks_autoconfig_and_causal_lm_mapping(
        self, monkeypatch
    ):
        from utils.adapter_merge_utils import _transformers_builds

        class _KnownCfg:
            pass

        class _NonCausalCfg:
            pass

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoConfig = MagicMock()
        fake_tf.AutoModelForCausalLM = MagicMock()
        fake_tf.AutoModelForCausalLM._model_mapping = {_KnownCfg: object}
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)

        fake_tf.AutoConfig.from_pretrained.return_value = _KnownCfg()
        assert _transformers_builds("org/model", revision="rev-1") is True
        fake_tf.AutoConfig.from_pretrained.assert_called_with(
            "org/model", revision="rev-1"
        )

        fake_tf.AutoConfig.from_pretrained.return_value = _NonCausalCfg()
        assert _transformers_builds("org/vlm") is False

        fake_tf.AutoConfig.from_pretrained.side_effect = OSError("no config.json")
        assert _transformers_builds("org/diffusers") is False

    def test_local_model_dir_uses_existing_dir_or_snapshot_download(
        self, tmp_path, monkeypatch
    ):
        from utils.adapter_merge_utils import _local_model_dir

        assert _local_model_dir(str(tmp_path)) == str(tmp_path)

        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.snapshot_download = MagicMock(return_value="/cache/snap")
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

        assert _local_model_dir("org/model", revision="rev-2") == "/cache/snap"
        assert fake_hf.snapshot_download.call_args.kwargs["revision"] == "rev-2"

    def test_merge_adapter_falls_back_to_safetensors_merge_with_revision(
        self, tmp_path
    ):
        from utils.adapter_merge_utils import merge_adapter

        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({"revision": "rev-42"})
        )
        with patch(
            "utils.adapter_merge_utils._transformers_builds", return_value=False
        ) as builds, patch(
            "utils.adapter_merge_utils._local_model_dir",
            return_value="/local/base",
        ) as local_dir, patch(
            "utils.safetensors_merge.merge_adapter_files"
        ) as merge_files:
            merge_adapter("org/custom", str(adapter_dir), str(tmp_path / "out"))

        builds.assert_called_once_with("org/custom", revision="rev-42")
        local_dir.assert_called_once_with("org/custom", revision="rev-42")
        merge_files.assert_called_once_with(
            "/local/base", str(adapter_dir), str(tmp_path / "out")
        )


def _tiny_llama(directory, model_type=None):
    """A tiny random Llama saved by transformers, and a PEFT adapter on it."""
    config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config)
    model.save_pretrained(directory / "base")
    if model_type is not None:
        config_path = directory / "base" / "config.json"
        config_json = json.loads(config_path.read_text())
        config_path.write_text(json.dumps({**config_json, "model_type": model_type}))
    return model


def _adapter(model, directory, use_rslora=False):
    lora = peft.LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "v_proj", "down_proj"],
        use_rslora=use_rslora,
    )
    adapted = peft.get_peft_model(model, lora)
    for name, parameter in adapted.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, std=0.02)
    adapted.save_pretrained(directory / "adapter")
    return adapted


@_NEEDS_REAL_PEFT
@pytest.mark.parametrize("use_rslora", [False, True], ids=["lora", "rslora"])
def test_the_merge_on_files_equals_peft_merge(tmp_path, use_rslora):
    from safetensors.torch import load_file

    from utils.safetensors_merge import merge_adapter_files

    model = _tiny_llama(tmp_path)
    adapted = _adapter(model, tmp_path, use_rslora)
    expected = adapted.merge_and_unload().state_dict()
    merge_adapter_files(
        str(tmp_path / "base"), str(tmp_path / "adapter"), str(tmp_path / "merged")
    )
    merged = load_file(str(tmp_path / "merged" / "model.safetensors"))
    assert set(merged) <= set(expected)
    for name, tensor in merged.items():
        torch.testing.assert_close(tensor, expected[name], rtol=1e-5, atol=1e-6)
    assert (tmp_path / "merged" / "config.json").is_file()


@_NEEDS_REAL_PEFT
def test_a_base_transformers_does_not_know_merges_on_its_files(tmp_path):
    from safetensors.torch import load_file

    from utils.adapter_merge_utils import merge_adapter

    model = _tiny_llama(tmp_path, model_type="brought_up_llama")
    adapted = _adapter(model, tmp_path)
    expected = adapted.merge_and_unload().state_dict()
    merge_adapter(
        str(tmp_path / "base"), str(tmp_path / "adapter"), str(tmp_path / "merged")
    )
    merged = load_file(str(tmp_path / "merged" / "model.safetensors"))
    for name, tensor in merged.items():
        torch.testing.assert_close(tensor, expected[name], rtol=1e-5, atol=1e-6)
    config = json.loads((tmp_path / "merged" / "config.json").read_text())
    assert config["model_type"] == "brought_up_llama"


@_NEEDS_REAL_PEFT
def test_an_adapter_the_merge_on_files_cannot_take_is_refused(tmp_path):
    from utils.safetensors_merge import merge_adapter_files

    model = _tiny_llama(tmp_path)
    _adapter(model, tmp_path)
    config_path = tmp_path / "adapter" / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config_path.write_text(json.dumps({**config, "rank_pattern": {"q_proj": 8}}))
    with pytest.raises(ValueError, match="rank_pattern isn't supported"):
        merge_adapter_files(
            str(tmp_path / "base"), str(tmp_path / "adapter"), str(tmp_path / "out")
        )
