# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
"""Image build step: create the AGENTIC_TRACES venv (python 3.12, InferenceX at the pinned ref, aiperf fork)
inside the tt-inference-server tree, the way run.py creates it at first use. Run from the tree's root. Needs
network (PyPI, github.com)."""
import os
import sys

sys.path.insert(0, os.getcwd())
from workflows.bootstrap_uv import bootstrap_uv

bootstrap_uv()
from workflows.model_spec import get_runtime_model_spec
from workflows.workflow_types import WorkflowVenvType
from workflows.workflow_venvs import VENV_CONFIGS

spec, _, _ = get_runtime_model_spec(
    model="deepseek-ai/DeepSeek-V4.1-Flash", device="blackhole_galaxy", impl="deepseek-v41-flash-b8-1m"
)
print("model_id", spec.model_id)
assert VENV_CONFIGS[WorkflowVenvType.AGENTIC_TRACES].setup(model_spec=spec)
print("BAKE_OK")
