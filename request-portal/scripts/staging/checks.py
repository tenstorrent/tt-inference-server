# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Local checks for staging tooling. No broker or media server required."""

import json
import os
import secrets
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from confluent_kafka import KafkaError, KafkaException
from fixtures import IMG, request_local, start_mock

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

    def test_retry_after(self):
        server = start_mock("A")
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        for after in (1, 5, 3600, "1\r\nInjected: value", -1, True, None):
            status, headers, _ = request_local(
                server.server_port, IMG, {"sequence": [503], "after": after}
            )
            self.assertNotIn("injected", headers)
            if type(after) is int and after > 0:
                self.assertEqual(status, 503)
                self.assertEqual(headers["retry-after"], str(after))
            else:
                self.assertEqual(status, 400)
                self.assertNotIn("retry-after", headers)

    @patch("run.AdminClient")
    @patch("run.sp.run", side_effect=OSError)
    def test_partial_create(self, command, admin):
        run = Live(options(["smoke", "--run", *self.args]))
        run.ca = run.work / "dc1.yml"
        client = admin.return_value
        client.list_topics.return_value.topics = {}
        absent = Mock()
        absent.result.side_effect = KafkaException(
            KafkaError(KafkaError.UNKNOWN_TOPIC_OR_PART)
        )
        client.delete_topics.side_effect = lambda names, **_: {names[0]: absent}
        with self.assertRaises(OSError):
            run.provision()
        run.finish()
        self.assertEqual(command.call_count, 1)
        self.assertEqual(
            [c.args[0] for c in client.delete_topics.call_args_list],
            [[run.topic(t)] for t in run.names],
        )

    @patch("run.AdminClient")
    def test_collision(self, admin):
        run = Live(options(["smoke", "--run", *self.args]))
        admin.return_value.list_topics.return_value.topics = {run.topic("image"): None}
        with self.assertRaisesRegex(RuntimeError, "collision"):
            run.provision()
        run.finish()
        admin.return_value.delete_topics.assert_not_called()

    def test_keep_topics(self):
        run = Live(options(["smoke", "--keep-topics", *self.args]))
        run.owned = [run.topic("image")]
        run.admincli = Mock()
        run.finish()
        run.admincli.delete_topics.assert_not_called()

    def test_cleanup_continues(self):
        run = Live(options(["smoke", *self.args]))
        run.owned = ["first", "second", "third"]
        run.close = Mock(side_effect=OSError)
        run.admincli = Mock()
        bad = Mock()
        bad.result.side_effect = RuntimeError
        run.admincli.delete_topics.side_effect = [
            OSError,
            {"second": bad},
            {"third": Mock()},
        ]
        with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
            run.finish()
        rows = [
            json.loads(line)
            for line in (run.work / "cleanup.jsonl").read_text().splitlines()
        ]
        self.assertEqual([r["deleted"] for r in rows], [False, False, True])

    @patch("run.request_local")
    def test_probe_outage(self, request):
        run = Live(options(["video", *self.args]))
        healthy = (200, {}, b'{"model_ready":true,"queue_size":0}')
        request.side_effect = [
            healthy,
            (202, {}, b'{"id":"v"}'),
            TimeoutError,
            (200, {}, b'{"status":"running"}'),
            (503, {}, b"busy"),
            (200, {}, b'{"status":"completed"}'),
            (200, {}, b"0000ftyp"),
            (200, {}, b"[]"),
        ]
        with patch("run.sp.run"), patch("run.time.sleep"), self.assertRaisesRegex(
            RuntimeError, "post-generation liveness"
        ):
            run.galaxy(True)
        rows = [
            json.loads(line)
            for line in (run.work / "liveness.jsonl").read_text().splitlines()
        ]
        self.assertEqual([r["ok"] for r in rows], [True, False, False, False])
        self.assertEqual(rows[2]["status"], 503)
        request.side_effect = [TimeoutError]
        with self.assertRaisesRegex(RuntimeError, "liveness missing"):
            run.galaxy(True)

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
