# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Local checks for staging tooling. No broker or media server required."""

import os
import secrets
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from confluent_kafka import KafkaError, KafkaException

from run import SCENARIOS, Live, options, watermarks


class Checks(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.args = [
            "--binary",
            sys.executable,
            "--output",
            work.name,
            "--config",
            str(Path(__file__).resolve().parents[2] / "config/request-portal.yml"),
        ]
        env = {
            "REQUEST_PORTAL_TEST_TLS_" + key: __file__ for key in ("CA", "CERT", "KEY")
        }
        env["REQUEST_PORTAL_TEST_BROKERS"] = "unused.invalid:9094"
        env["REQUEST_PORTAL_MEDIA_KEY"] = secrets.token_hex()
        override = patch.dict(os.environ, env, clear=True)
        override.start()
        self.addCleanup(override.stop)

    def test_configs(self):
        seen = set()
        for suite, cases in SCENARIOS.items():
            for case in cases:
                with self.subTest(case=case):
                    run = Live(options([case, *self.args]))
                    config = run.config(
                        "dc1", ["http://127.0.0.1:8000"], run.pa
                    ).read_text()
                    self.assertNotIn(run.prefix, seen)
                    seen.add(run.prefix)
                    for name in run.names:
                        self.assertIn(run.topic(name), config)
                    self.assertEqual("retry_journal_dir" in config, suite == "dlq")
                    self.assertNotIn(os.environ["REQUEST_PORTAL_MEDIA_KEY"], config)
                    self.assertEqual(
                        "${REQUEST_PORTAL_MEDIA_KEY}" in config, run.a.real
                    )

    @patch("run.AdminClient")
    @patch("fixtures.sp.run")
    def test_default(self, command, admin):
        run = Live(options(["image", *self.args]))
        run.setup()
        run.finish()
        admin.assert_not_called()
        command.assert_called_once_with(
            [run.bin, "check", "-c", run.ca], check=True, timeout=30
        )

    def test_leader_change(self):
        client = Mock()
        client.get_watermark_offsets.side_effect = [
            KafkaException(KafkaError(KafkaError.NOT_LEADER_FOR_PARTITION)),
            (0, 42),
        ]
        self.assertEqual(watermarks(client, None), (0, 42))

    def test_permanent_or_expired(self):
        for code, timeout in [
            (KafkaError.TOPIC_AUTHORIZATION_FAILED, 8),
            (KafkaError.LEADER_NOT_AVAILABLE, 0),
        ]:
            client = Mock()
            client.get_watermark_offsets.side_effect = KafkaException(KafkaError(code))
            with self.assertRaises(KafkaException):
                watermarks(client, None, timeout)
            self.assertEqual(client.get_watermark_offsets.call_count, 1)


if __name__ == "__main__":
    unittest.main()
