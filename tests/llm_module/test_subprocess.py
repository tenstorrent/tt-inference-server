# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""run_command keeps secret values out of the log but passes them on."""

import json
import logging
import sys

import pytest

from llm_module.drivers._subprocess import run_command

KEY = "secret-token-value"
CHILD_CHECKS_ARGS = (
    "import json, os, sys; "
    "sys.exit(sys.argv[1:] != json.loads(os.environ['EXPECTED_ARGS']))"
)


@pytest.mark.parametrize(
    "args, shown",
    [
        (["--api-key", KEY], "--api-key <redacted>"),
        (["--api-key=" + KEY], "--api-key=<redacted>"),
        (
            ["--header", "Authorization=Bearer " + KEY],
            "--header Authorization=Bearer <redacted>",
        ),
        (["-e", "AUTH_TOKEN=" + KEY], "-e AUTH_TOKEN=<redacted>"),
        (
            ["--data", "prompt_tokens=128,output_tokens=64"],
            "--data prompt_tokens=128,output_tokens=64",
        ),
    ],
)
def test_executing_log_redacts_secrets(caplog, args, shown):
    caplog.set_level(logging.INFO, logger="llm_module.drivers._subprocess")
    cmd = [sys.executable, "-c", CHILD_CHECKS_ARGS, *args]

    assert run_command(cmd, env={"EXPECTED_ARGS": json.dumps(args)}) == 0
    assert KEY not in caplog.text
    assert shown in caplog.text


def test_timeout_log_redacts_api_key(caplog):
    caplog.set_level(logging.INFO, logger="llm_module.drivers._subprocess")
    cmd = [sys.executable, "-c", "import time; time.sleep(30)", "--api-key", KEY]

    assert run_command(cmd, timeout_s=0.5) == 124
    assert KEY not in caplog.text
    assert "--api-key <redacted>" in caplog.text
