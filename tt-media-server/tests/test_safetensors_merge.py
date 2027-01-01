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
import os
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

    def isfinite(self):
        return np.isfinite(self._arr)

    def __matmul__(self, other):
        return _FakeTensor(self._arr @ other._arr)

    def __mul__(self, scalar):
        return _FakeTensor(self._arr * scalar)

    def __add__(self, other):
        return _FakeTensor(self._arr + other._arr)


def _install_fake_safetensors(
    monkeypatch, store: dict, *, read_calls: list | None = None
):
    """Stub `safetensors` and `safetensors.torch` backed by an in-memory *store*."""

    class _SafeOpen:
        def __init__(self, path, framework="pt"):
            self._path = path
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
            if read_calls is not None:
                read_calls.append((self._path, name))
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
        base_config=None,
        w_q_override=None,
        read_calls=None,
    ):
        base_dir = tmp_path / "base"
        adapter_dir = tmp_path / "adapter"
        out_dir = tmp_path / "merged"
        base_dir.mkdir(parents=True)
        adapter_dir.mkdir(parents=True)

        # Distinct non-symmetric A and B so delta.T != delta.reshape(...) under fan_in_fan_out.
        w_q = (
            w_q_override
            if w_q_override is not None
            else np.arange(12, dtype=np.float16).reshape(4, 3)
        )
        w_other = np.ones((2, 2), dtype=np.float32)
        a = np.array([[0.25, -0.5, 0.75], [-0.125, 0.5, 0.25]], dtype=np.float32)
        b = np.array(
            [[0.5, -0.25], [0.125, 0.75], [-0.5, 0.25], [0.25, 0.5]], dtype=np.float32
        )
        if fan_in_fan_out and w_q_override is None:
            w_q = w_q.T.copy()

        store = {}
        if sharded:
            s1 = base_dir / "model-00001-of-00002.safetensors"
            s2 = base_dir / "model-00002-of-00002.safetensors"
            s1.write_bytes(b"s1")
            s2.write_bytes(b"untouched-shard-bytes")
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
        (base_dir / "config.json").write_text(
            json.dumps(
                base_config if base_config is not None else {"model_type": "custom"}
            )
        )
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
        _install_fake_safetensors(monkeypatch, store, read_calls=read_calls)
        return base_dir, adapter_dir, out_dir, store, w_q, a, b

    @pytest.mark.parametrize(
        "use_rslora, fan_in_fan_out, sharded",
        [
            (False, False, False),
            (True, False, False),
            (False, True, True),
        ],
        ids=["lora", "rslora", "fan_in_fan_out_sharded"],
    )
    def test_merges_shards_computes_exact_delta_and_skips_extra_weights(
        self, tmp_path, monkeypatch, use_rslora, fan_in_fan_out, sharded
    ):
        from utils.safetensors_merge import merge_adapter_files

        read_calls: list = []
        base_dir, adapter_dir, out_dir, store, w_q, a, b = self._setup_case(
            tmp_path,
            monkeypatch,
            use_rslora=use_rslora,
            fan_in_fan_out=fan_in_fan_out,
            sharded=sharded,
            read_calls=read_calls,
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
        # save_file writes into the staging dir before atomic os.replace into out_dir.
        staged_keys = [
            k
            for k in store
            if k.endswith(os.sep + shard_name) and ".safetensors_merge_" in k
        ]
        assert len(staged_keys) == 1
        merged = store[staged_keys[0]]["tensors"]
        np.testing.assert_allclose(
            merged["model.layers.0.self_attn.q_proj.weight"]._arr, expected
        )
        assert (out_dir / shard_name).is_file()
        assert (out_dir / "config.json").is_file()
        assert not (out_dir / "consolidated.safetensors").exists()
        assert not (out_dir / "pytorch_model.bin").exists()
        if sharded:
            assert (out_dir / "model.safetensors.index.json").is_file()
            # Untouched shard 2 is copied verbatim without deserializing its tensors.
            assert (
                out_dir / "model-00002-of-00002.safetensors"
            ).read_bytes() == b"untouched-shard-bytes"
            assert not any(
                "model-00002-of-00002.safetensors" in p for p, _ in read_calls
            )

    @pytest.mark.parametrize(
        "extra, match",
        [
            ({"peft_type": "IA3"}, "not a LoRA adapter"),
            ({"rank_pattern": {"q_proj": 8}}, "rank_pattern isn't supported"),
            ({"alpha_pattern": {"q_proj": 16}}, "alpha_pattern isn't supported"),
            ({"use_dora": True}, "DoRA adapters aren't supported"),
            (
                {"alora_invocation_tokens": [1, 2]},
                "alora_invocation_tokens isn't supported",
            ),
            (
                {"init_lora_weights": "pissa"},
                "init_lora_weights='pissa' isn't supported",
            ),
            ({"bias": "lora_only"}, "trained biases"),
            ({"future_flag": True}, "future_flag isn't supported"),
            ({"r": 0}, "LoRA rank r must be a positive integer"),
            ({"r": True}, "LoRA rank r must be a positive integer"),
            ({"r": 4.9}, "LoRA rank r must be a positive integer"),
            ({"lora_alpha": "4"}, "lora_alpha must be a finite number"),
            ({"use_rslora": "false"}, "use_rslora must be a bool"),
            ({"fan_in_fan_out": "false"}, "fan_in_fan_out must be a bool"),
        ],
        ids=[
            "peft_type",
            "rank_pattern",
            "alpha_pattern",
            "dora",
            "alora",
            "pissa",
            "bias",
            "unknown_flag",
            "r_zero",
            "r_bool",
            "r_float",
            "alpha_str",
            "rslora_str",
            "fan_in_fan_out_str",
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
        assert not out_dir.exists()

    @pytest.mark.parametrize(
        "adapter_tensors, match",
        [
            ({}, "holds no LoRA adapter weights"),
            (
                {"unexpected.weight": _FakeTensor(np.zeros((2, 2)))},
                "no LoRA A or B weight",
            ),
            (
                {
                    "base_model.model.m.lora_A.weight": _FakeTensor(np.zeros((2, 3))),
                    "m.lora_A.weight": _FakeTensor(np.zeros((2, 3))),
                    "m.lora_B.weight": _FakeTensor(np.zeros((4, 2))),
                },
                "duplicate lora_A",
            ),
            ({"m.lora_A.weight": _FakeTensor(np.zeros((2, 3)))}, "lacks A or B"),
            (
                {
                    "model.layers.0.self_attn.q_proj.lora_A.weight": _FakeTensor(
                        np.zeros((2, 5), dtype=np.float32)
                    ),
                    "model.layers.0.self_attn.q_proj.lora_B.weight": _FakeTensor(
                        np.zeros((4, 2), dtype=np.float32)
                    ),
                },
                "the adapter's update is",
            ),
            (
                {
                    "model.layers.0.self_attn.q_proj.lora_A.weight": _FakeTensor(
                        np.zeros((4, 3), dtype=np.float32)
                    ),
                    "model.layers.0.self_attn.q_proj.lora_B.weight": _FakeTensor(
                        np.zeros((4, 4), dtype=np.float32)
                    ),
                },
                "does not match adapter_config.json r=2",
            ),
            (
                {
                    "model.layers.0.self_attn.q_proj.lora_A.weight": _FakeTensor(
                        np.zeros((2, 3, 1), dtype=np.float32)
                    ),
                    "model.layers.0.self_attn.q_proj.lora_B.weight": _FakeTensor(
                        np.zeros((4, 2, 1), dtype=np.float32)
                    ),
                },
                "only 2-D LoRA weights are supported",
            ),
            (
                {
                    "model.missing.lora_A.weight": _FakeTensor(np.zeros((2, 3))),
                    "model.missing.lora_B.weight": _FakeTensor(np.zeros((4, 2))),
                },
                "has no weights .* that the adapter adapts",
            ),
        ],
        ids=[
            "empty",
            "non_lora_key",
            "duplicate_a",
            "missing_b",
            "shape_mismatch",
            "rank_mismatch",
            "non_2d",
            "unmatched",
        ],
    )
    def test_refuses_malformed_adapter_tensors_without_leaving_partial_output(
        self, tmp_path, monkeypatch, adapter_tensors, match
    ):
        from utils.safetensors_merge import merge_adapter_files

        base_dir, adapter_dir, out_dir, *_ = self._setup_case(
            tmp_path, monkeypatch, adapter_tensors=adapter_tensors
        )
        with pytest.raises(ValueError, match=match):
            merge_adapter_files(str(base_dir), str(adapter_dir), str(out_dir))
        assert not out_dir.exists()

    def test_refuses_bad_shard_paths_same_dir_quantized_and_overflow_weights(
        self, tmp_path, monkeypatch
    ):
        from utils.safetensors_merge import merge_adapter_files

        # Same base_dir == output_dir refused before modifying anything.
        b0, a0, _, *_ = self._setup_case(tmp_path / "same", monkeypatch)
        with pytest.raises(ValueError, match="must be distinct"):
            merge_adapter_files(str(b0), str(a0), str(b0))

        # Path traversal & empty weight_map in model.safetensors.index.json are refused.
        for case, wmap in (
            ("trav", {"m.weight": "../victim.safetensors"}),
            ("abs", {"m.weight": "/tmp/escape.safetensors"}),
            ("empty_map", {}),
        ):
            b, a, o, *_ = self._setup_case(tmp_path / case, monkeypatch, sharded=True)
            (b / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": wmap})
            )
            with pytest.raises(
                ValueError, match="invalid safetensors shard name|non-empty weight_map"
            ):
                merge_adapter_files(str(b), str(a), str(o))
            assert not o.exists()

        # Non-float (int8) base weight & quantization_config are refused.
        b_int, a_int, o_int, *_ = self._setup_case(
            tmp_path / "int8",
            monkeypatch,
            w_q_override=np.ones((4, 3), dtype=np.int8),
        )
        with pytest.raises(ValueError, match="unsupported base weight dtype"):
            merge_adapter_files(str(b_int), str(a_int), str(o_int))

        b_q, a_q, o_q, *_ = self._setup_case(
            tmp_path / "quant",
            monkeypatch,
            base_config={
                "model_type": "custom",
                "quantization_config": {"quant_method": "fp8"},
            },
        )
        with pytest.raises(ValueError, match="quantized base models"):
            merge_adapter_files(str(b_q), str(a_q), str(o_q))

        # FP16 overflow to Inf is refused.
        b_ovf, a_ovf, o_ovf, *_ = self._setup_case(
            tmp_path / "ovf",
            monkeypatch,
            w_q_override=np.full((4, 3), 65500.0, dtype=np.float16),
            adapter_config_extra={"lora_alpha": 1000},
        )
        with pytest.raises(ValueError, match="non-finite values"):
            merge_adapter_files(str(b_ovf), str(a_ovf), str(o_ovf))
        assert not o_ovf.exists()

    def test_unties_config_when_tied_checkpoint_adapts_lm_head(
        self, tmp_path, monkeypatch
    ):
        from utils.safetensors_merge import merge_adapter_files

        base_dir = tmp_path / "base"
        adapter_dir = tmp_path / "adapter"
        out_dir = tmp_path / "merged"
        base_dir.mkdir()
        adapter_dir.mkdir()
        (base_dir / "model.safetensors").write_bytes(b"s")
        (base_dir / "config.json").write_text(
            json.dumps({"model_type": "custom", "tie_word_embeddings": True})
        )
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4})
        )
        w = np.ones((4, 3), dtype=np.float32)
        store = {
            str(base_dir / "model.safetensors"): {
                "tensors": {
                    "model.embed_tokens.weight": _FakeTensor(w),
                    "lm_head.weight": _FakeTensor(w.copy()),
                },
                "metadata": {"format": "pt"},
            },
            str(adapter_dir / "adapter_model.safetensors"): {
                "tensors": {
                    "base_model.model.lm_head.lora_A.weight": _FakeTensor(
                        np.ones((2, 3), dtype=np.float32)
                    ),
                    "base_model.model.lm_head.lora_B.weight": _FakeTensor(
                        np.ones((4, 2), dtype=np.float32)
                    ),
                }
            },
        }
        _install_fake_safetensors(monkeypatch, store)
        merge_adapter_files(str(base_dir), str(adapter_dir), str(out_dir))
        assert (
            json.loads((out_dir / "config.json").read_text())["tie_word_embeddings"]
            is False
        )

    def test_refuses_base_dir_without_safetensors(self, tmp_path, monkeypatch):
        from utils.safetensors_merge import merge_adapter_files

        base_dir, adapter_dir, out_dir, *_ = self._setup_case(tmp_path, monkeypatch)
        (base_dir / "model.safetensors").unlink()
        with pytest.raises(FileNotFoundError, match="holds no model.safetensors"):
            merge_adapter_files(str(base_dir), str(adapter_dir), str(out_dir))


class TestAdapterMergeUtilsFallback:
    def test_reads_and_strips_revision_from_adapter_config(self, tmp_path):
        from utils.adapter_merge_utils import _adapter_revision

        assert _adapter_revision(str(tmp_path)) is None
        (tmp_path / "adapter_config.json").write_text(
            json.dumps({"revision": "  rev-abc  "})
        )
        assert _adapter_revision(str(tmp_path)) == "rev-abc"
        (tmp_path / "adapter_config.json").write_text(json.dumps({"revision": "  "}))
        assert _adapter_revision(str(tmp_path)) is None

    def test_transformers_builds_checks_autoconfig_and_propagates_network_errors(
        self, tmp_path, monkeypatch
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

        fake_tf.AutoConfig.from_pretrained.side_effect = OSError(
            "org/diffusers does not appear to have a file named config.json."
        )
        assert _transformers_builds("org/diffusers") is False
        assert _transformers_builds(str(tmp_path)) is False

        # Transient network / auth errors and missing local paths must propagate instead of falling back.
        fake_tf.AutoConfig.from_pretrained.side_effect = OSError(
            "401 Unauthorized: gated repo"
        )
        with pytest.raises(OSError, match="401 Unauthorized"):
            _transformers_builds("org/gated-model")

        fake_tf.AutoConfig.from_pretrained.side_effect = OSError(
            "config.json not found"
        )
        with pytest.raises(OSError, match="config.json not found"):
            _transformers_builds(str(tmp_path / "does_not_exist"))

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
        patterns = fake_hf.snapshot_download.call_args.kwargs["allow_patterns"]
        assert "*.tiktoken" in patterns and "*.py" in patterns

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

    def test_merge_adapter_peft_path_forwards_revision(self, tmp_path, monkeypatch):
        from utils.adapter_merge_utils import merge_adapter

        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({"revision": "rev-peft"})
        )
        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoModelForCausalLM = MagicMock()
        fake_tf.AutoTokenizer = MagicMock()
        fake_peft = types.ModuleType("peft")
        fake_peft.PeftModel = MagicMock()
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)
        monkeypatch.setitem(sys.modules, "peft", fake_peft)

        with patch(
            "utils.adapter_merge_utils._transformers_builds", return_value=True
        ), patch("utils.adapter_merge_utils._resolve_dtype", return_value="bf16"):
            merge_adapter(
                "org/llama",
                str(adapter_dir),
                str(tmp_path / "out"),
                verify_load=False,
            )

        assert (
            fake_tf.AutoModelForCausalLM.from_pretrained.call_args.kwargs["revision"]
            == "rev-peft"
        )
        assert (
            fake_tf.AutoTokenizer.from_pretrained.call_args.kwargs["revision"]
            == "rev-peft"
        )


def _tiny_llama(directory, model_type=None, dtype=None):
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
    if dtype is not None:
        model = model.to(dtype)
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
@pytest.mark.parametrize(
    "use_rslora, dtype_name",
    [(False, "float32"), (True, "float32"), (False, "bfloat16"), (False, "float16")],
    ids=["lora_fp32", "rslora_fp32", "lora_bf16", "lora_fp16"],
)
def test_the_merge_on_files_equals_peft_merge(tmp_path, use_rslora, dtype_name):
    from safetensors.torch import load_file

    from utils.safetensors_merge import merge_adapter_files

    dtype = getattr(torch, dtype_name)
    model = _tiny_llama(tmp_path, dtype=dtype)
    adapted = _adapter(model, tmp_path, use_rslora)
    expected = adapted.merge_and_unload().state_dict()
    merge_adapter_files(
        str(tmp_path / "base"), str(tmp_path / "adapter"), str(tmp_path / "merged")
    )
    merged = load_file(str(tmp_path / "merged" / "model.safetensors"))
    assert set(merged) <= set(expected)
    tol = {"float32": (1e-5, 1e-6), "bfloat16": (1e-2, 1e-3), "float16": (2e-3, 1e-3)}[
        dtype_name
    ]
    for name, tensor in merged.items():
        assert tensor.dtype == dtype
        torch.testing.assert_close(tensor, expected[name], rtol=tol[0], atol=tol[1])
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


def test_validate_shard_name_allows_hf_cache_blobs_symlink_and_rejects_escape(tmp_path):
    from utils.safetensors_merge import _shards

    repo = tmp_path / "models--org--demo"
    blobs = repo / "blobs"
    snap = repo / "snapshots" / "deadbeef"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    blob = blobs / "abc123etag"
    blob.write_bytes(b"shard-bytes")
    shard_link = snap / "model-00001-of-00002.safetensors"
    shard_link.symlink_to(os.path.relpath(blob, snap))
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": shard_link.name}})
    )
    assert _shards(str(snap)) == [shard_link.name]

    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"escape")
    bad_link = snap / "model-00002-of-00002.safetensors"
    bad_link.symlink_to(outside)
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": bad_link.name}})
    )
    with pytest.raises(ValueError, match="resolves outside"):
        _shards(str(snap))

    # Two-hop shared hub/blobs symlink chain is also allowed for models--* snapshots.
    hub_blobs = tmp_path / "blobs"
    hub_blobs.mkdir()
    shared_blob = hub_blobs / "sharedetag"
    shared_blob.write_bytes(b"shared-bytes")
    repo_link = blobs / "sharedetag"
    repo_link.symlink_to(os.path.relpath(shared_blob, blobs))
    shard_link_shared = snap / "model-00003-of-00003.safetensors"
    shard_link_shared.symlink_to(os.path.relpath(repo_link, snap))
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": shard_link_shared.name}})
    )
    assert _shards(str(snap)) == [shard_link_shared.name]

    # Single-shard model.safetensors also validates symlink containment.
    single = tmp_path / "single"
    single.mkdir()
    (single / "model.safetensors").symlink_to(outside)
    with pytest.raises(ValueError, match="resolves outside"):
        _shards(str(single))


def test_transformers_builds_propagates_hub_gated_and_http_errors_with_config_url(
    monkeypatch,
):
    from types import SimpleNamespace

    from utils.adapter_merge_utils import _transformers_builds

    class GatedRepoError(Exception):
        pass

    class EntryNotFoundError(Exception):
        pass

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(*_a, **_kw):
            cause = GatedRepoError("403 Forbidden")
            raise OSError(
                "You are trying to access a gated repo: https://huggingface.co/org/m/resolve/main/config.json"
            ) from cause

    fake_transformers = SimpleNamespace(
        AutoConfig=_FakeAutoConfig,
        AutoModelForCausalLM=SimpleNamespace(_model_mapping={}),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    with pytest.raises(OSError, match="gated repo"):
        _transformers_builds("org/m")

    class _FakeAutoConfigMissing:
        @staticmethod
        def from_pretrained(*_a, **_kw):
            raise OSError(
                "404 Client Error for .../config.json"
            ) from EntryNotFoundError("missing")

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoConfig=_FakeAutoConfigMissing,
            AutoModelForCausalLM=SimpleNamespace(_model_mapping={}),
        ),
    )
    assert _transformers_builds("org/m") is False


def test_safetensors_merge_rejects_megatron_int_lora_unties_default_and_replaces_existing_dir(
    tmp_path, monkeypatch
):
    from utils.safetensors_merge import merge_adapter_files

    helper = TestSafetensorsMergeUnit()
    # 1. megatron_config and ensure_weight_tying are refused when truthy.
    for key, val in (("megatron_config", {"tp": 2}), ("ensure_weight_tying", True)):
        base, adapter, out, *_ = helper._setup_case(
            tmp_path / f"bad_{key}", monkeypatch, adapter_config_extra={key: val}
        )
        with pytest.raises(ValueError, match=f"{key} isn't supported"):
            merge_adapter_files(str(base), str(adapter), str(out))

    # 2. Integer LoRA A/B dtypes are refused.
    base, adapter, out, *_ = helper._setup_case(
        tmp_path / "int_lora",
        monkeypatch,
        adapter_tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": _FakeTensor(
                np.ones((2, 3), dtype=np.int8)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": _FakeTensor(
                np.ones((4, 2), dtype=np.float32)
            ),
        },
    )
    with pytest.raises(ValueError, match="unsupported LoRA A dtype"):
        merge_adapter_files(str(base), str(adapter), str(out))

    # 3. Omitted tie_word_embeddings (HF default True) is set to False when lm_head.weight is adapted,
    #    and replacing an existing output_dir removes stale index/shards atomically.
    base, adapter, out, store, *_ = helper._setup_case(
        tmp_path / "untie_and_replace",
        monkeypatch,
        sharded=False,
        base_config={"model_type": "gpt2"},
        adapter_tensors={
            "base_model.model.lm_head.lora_A.weight": _FakeTensor(
                np.ones((2, 3), dtype=np.float32)
            ),
            "base_model.model.lm_head.lora_B.weight": _FakeTensor(
                np.ones((4, 2), dtype=np.float32)
            ),
        },
    )
    store[str(base / "model.safetensors")]["tensors"]["lm_head.weight"] = _FakeTensor(
        np.ones((4, 3), dtype=np.float32)
    )
    out.mkdir(parents=True)
    (out / "model.safetensors.index.json").write_text("{}")
    (out / "model-00001-of-00002.safetensors").write_bytes(b"stale")
    merge_adapter_files(str(base), str(adapter), str(out))
    assert not (out / "model.safetensors.index.json").exists()
    assert not (out / "model-00001-of-00002.safetensors").exists()
    assert json.loads((out / "config.json").read_text())["tie_word_embeddings"] is False
