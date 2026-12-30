# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Merge a LoRA adapter into its base model, producing a servable checkpoint.

This runs under the *inference* transformers version, in a dedicated venv (see
`scripts/build_merge_venv.py`). A base model whose architecture `transformers`
doesn't know (a model brought up for training alone, say) is merged on its
safetensors files instead (`utils.safetensors_merge`), which needs no model code.
"""

import argparse
import gc
import json
import os
import subprocess
import sys
from typing import Optional

from utils.logger import TTLogger

logger = TTLogger()


def _merge_venv_python() -> str:
    """Interpreter that runs the merge.

    Uses ``ADAPTER_MERGE_PYTHON`` when explicitly configured, else the dedicated
    ``${TT_METAL_HOME}/merge-venv/bin/python`` when built into a ``BUILD_TT_TRAIN=true``
    image, falling back to ``sys.executable`` otherwise.
    """
    configured = os.getenv("ADAPTER_MERGE_PYTHON")
    if configured:
        return configured
    tt_metal_home = os.getenv("TT_METAL_HOME")
    if tt_metal_home:
        candidate = os.path.join(tt_metal_home, "merge-venv", "bin", "python")
        if os.path.isfile(candidate):
            return candidate
    return sys.executable


def _app_root() -> str:
    """Dir from which `python -m utils.adapter_merge_utils` resolves, used as the
    child's cwd. Derived from *this* module's location so it stays correct
    regardless of which caller launches the subprocess."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_dtype(dtype_str: str):
    """Map a `"torch.<dtype>"` string to the actual dtype (torch imported lazily
    so this module stays importable outside the merge venv)."""
    import torch

    mapping = {
        "torch.bfloat16": torch.bfloat16,
        "torch.float16": torch.float16,
        "torch.float32": torch.float32,
    }
    if dtype_str not in mapping:
        raise ValueError(
            f"Unsupported dtype '{dtype_str}', must be one of {list(mapping)}"
        )
    return mapping[dtype_str]


def _adapter_revision(adapter_path: str) -> Optional[str]:
    """Read the pinned base-model revision from adapter_config.json, if present."""
    config_path = os.path.join(adapter_path, "adapter_config.json")
    try:
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        return None
    revision = config.get("revision") if isinstance(config, dict) else None
    return revision.strip() if isinstance(revision, str) and revision.strip() else None


def merge_adapter(
    base_model_name: str,
    adapter_path: str,
    output_dir: str,
    dtype_str: str = "torch.bfloat16",
    verify_load: bool = True,
) -> None:
    """Merge `adapter_path` into `base_model_name`, writing to `output_dir`."""
    if not os.path.isdir(adapter_path):
        raise FileNotFoundError(f"Adapter path does not exist: {adapter_path}")
    revision = _adapter_revision(adapter_path)
    if not _transformers_builds(base_model_name, revision=revision):
        from utils.safetensors_merge import merge_adapter_files

        logger.info(
            f"transformers doesn't know the architecture of '{base_model_name}': "
            "merging on its safetensors files"
        )
        merge_adapter_files(
            _local_model_dir(base_model_name, revision=revision),
            adapter_path,
            output_dir,
        )
        logger.info(f"Adapter merge complete: {output_dir}")
        return

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = _resolve_dtype(dtype_str)
    load_kwargs = {"revision": revision} if revision else {}

    logger.info(f"Loading base model '{base_model_name}' (dtype={torch_dtype})")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        **load_kwargs,
    )

    logger.info(f"Merging LoRA adapter from {adapter_path}")
    merged_model = PeftModel.from_pretrained(
        base_model, adapter_path
    ).merge_and_unload()

    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Saving merged model to {output_dir}")
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    # save_pretrained writes the config + weights but not the tokenizer, so pull
    # it from the base model to keep the checkpoint self-contained.
    AutoTokenizer.from_pretrained(base_model_name, **load_kwargs).save_pretrained(
        output_dir
    )

    # Free the model before the gate reloads it, keeping peak memory at ~one model.
    del merged_model, base_model
    gc.collect()

    if verify_load:
        _verify_merged_model_loads(output_dir, torch_dtype)
    logger.info(f"Adapter merge complete: {output_dir}")


def _transformers_builds(
    base_model_name: str, *, revision: Optional[str] = None
) -> bool:
    """Whether `transformers` can build the base model as AutoModelForCausalLM."""
    from transformers import AutoConfig, AutoModelForCausalLM

    load_kwargs = {"revision": revision} if revision else {}
    try:
        config = AutoConfig.from_pretrained(base_model_name, **load_kwargs)
    except (ValueError, KeyError):
        return False
    except OSError as exc:
        # Only fall back when a checkpoint genuinely lacks config.json (e.g. non-standard / diffusers layout);
        # let missing local paths, network errors, and Hub auth/gated-repo errors propagate.
        is_local_missing_cfg = os.path.isdir(base_model_name) and not os.path.isfile(
            os.path.join(base_model_name, "config.json")
        )
        if is_local_missing_cfg:
            return False
        cause = exc.__cause__
        cause_name = type(cause).__name__ if cause is not None else ""
        if cause_name == "EntryNotFoundError":
            return False
        if cause is not None:
            raise
        msg = str(exc).lower()
        if "does not appear to have a file named config.json" in msg and not (
            os.path.isabs(base_model_name) or base_model_name.startswith((".", "~"))
        ):
            return False
        raise
    mapping = getattr(AutoModelForCausalLM, "_model_mapping", None)
    if mapping is not None and type(config) not in mapping:
        return False
    return True


def _local_model_dir(base_model_name: str, *, revision: Optional[str] = None) -> str:
    """A local directory of the base model: as given, or its hub snapshot (weights,
    config and tokenizer files)."""
    if os.path.isdir(base_model_name):
        return base_model_name
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=base_model_name,
        revision=revision,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.model",
            "*.txt",
            "*.jinja",
            "*.tiktoken",
            "*.py",
        ],
    )


def _verify_merged_model_loads(output_dir: str, torch_dtype) -> None:
    """Reload the merged checkpoint to prove it is servable before completion."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Verifying merged checkpoint loads back from {output_dir}")
    model = AutoModelForCausalLM.from_pretrained(
        output_dir, torch_dtype=torch_dtype, low_cpu_mem_usage=True
    )
    del model
    gc.collect()
    AutoTokenizer.from_pretrained(output_dir)
    logger.info("Merged checkpoint verified: loads under the inference transformers")


def _build_merge_cmd_and_env(
    base_model_name: str,
    adapter_path: str,
    output_dir: str,
    *,
    python_executable: Optional[str] = None,
    cwd: Optional[str] = None,
    dtype_str: str = "torch.bfloat16",
) -> tuple[list[str], str, dict[str, str]]:
    """Build the subprocess command, working directory, and isolated env for
    ``python -m utils.adapter_merge_utils`` (shared by sync & async callers)."""
    if python_executable is None:
        python_executable = _merge_venv_python()
    if cwd is None:
        cwd = _app_root()
    cmd = [
        python_executable,
        "-m",
        "utils.adapter_merge_utils",
        "--base-model",
        base_model_name,
        "--adapter-path",
        adapter_path,
        "--output-dir",
        output_dir,
        "--dtype",
        dtype_str,
    ]
    # Point PYTHONPATH only at the app dir so the child imports the merge venv's
    # transformers/peft, and drop TT_METAL_HOME so the forge site-packages
    # can't leak back onto the path.
    env = {**os.environ, "PYTHONPATH": cwd}
    env.pop("TT_METAL_HOME", None)
    return cmd, cwd, env


def run_merge_subprocess(
    base_model_name: str,
    adapter_path: str,
    output_dir: str,
    *,
    python_executable: Optional[str] = None,
    cwd: Optional[str] = None,
    dtype_str: str = "torch.bfloat16",
) -> None:
    """Run `merge_adapter` in the merge venv (a separate interpreter)."""
    cmd, cwd, env = _build_merge_cmd_and_env(
        base_model_name,
        adapter_path,
        output_dir,
        python_executable=python_executable,
        cwd=cwd,
        dtype_str=dtype_str,
    )

    logger.info(f"Launching adapter merge subprocess: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Adapter merge subprocess failed (exit {proc.returncode}).\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )


def main() -> None:
    """CLI entrypoint, invoked as `python -m utils.adapter_merge_utils` in the
    merge venv (see `run_merge_subprocess`)."""
    parser = argparse.ArgumentParser(
        description="Merge a LoRA adapter into its base model"
    )
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dtype", default="torch.bfloat16")
    parser.add_argument(
        "--no-verify-load",
        action="store_true",
        help="Skip the load-test gate (not recommended).",
    )
    args = parser.parse_args()

    merge_adapter(
        args.base_model,
        args.adapter_path,
        args.output_dir,
        args.dtype,
        verify_load=not args.no_verify_load,
    )


if __name__ == "__main__":
    main()
