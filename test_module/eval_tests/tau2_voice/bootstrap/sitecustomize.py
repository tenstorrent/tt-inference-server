# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Patches tau2 at interpreter start when TT_TAU2_VOICE=1.

The runner puts this directory on PYTHONPATH, so the tau2 process and every
benchmark worker it spawns (``python -m tau2.runner.worker``, same environment)
run the patch before importing tau2. A failed patch stops the process: site.py
would only print the error and carry on with stock tau2, which would call
Deepgram and ElevenLabs.
"""

import os
import sys

if os.environ.get("TT_TAU2_VOICE") == "1":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    try:
        from tau2_voice.patch import install

        install()
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"tau2 voice patch failed: {type(e).__name__}: {e}") from e
