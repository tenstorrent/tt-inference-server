# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The merge of a LoRA adapter on safetensors files (utils.safetensors_merge), which
needs no model code: equal to peft's merge, and what the merge venv falls back to for
a base model whose architecture transformers doesn't know. It needs the merge venv's
torch, transformers and peft, which tests/conftest.py replaces with mocks when they
aren't imported first:

    python -m pytest --noconftest tests/test_safetensors_merge.py   # with them installed
"""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
if not all(
    isinstance(getattr(m, "__file__", None), str) for m in (torch, transformers, peft)
):
    pytest.skip("needs the real torch, transformers and peft", allow_module_level=True)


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
