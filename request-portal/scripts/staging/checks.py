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

import pika
from fixtures import IMG, request_local, start_mock

from run import SCENARIOS, Live, decode_message, options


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
            "REQUEST_PORTAL_TEST_AMQP_" + key: __file__ for key in ("CA", "CERT", "KEY")
        }
        env["REQUEST_PORTAL_TEST_AMQPS_URL"] = "amqps://unused.invalid/test"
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

    @patch("run.pika.BlockingConnection")
    @patch("fixtures.sp.run")
    def test_default(self, command, admin):
        run = Live(options(["image", *self.args]))
        run.setup()
        run.finish()
        admin.assert_not_called()
        command.assert_called_once_with(
            [run.bin, "check", "-c", run.ca], check=True, timeout=30
        )

    @patch("run.Live.exists", return_value=False)
    @patch("run.sp.run")
    @patch("run.Live.channel")
    def test_job_smoke_observes_sender_replies(self, channel, command, exists):
        run = Live(options(["jobs", "--run", *self.args]))
        run.ca = run.work / "dc1.yml"
        run.provision()
        self.assertEqual(set(run.observers), set(run.names[:4]))
        ch = channel.return_value.__enter__.return_value
        ch.queue_bind.assert_any_call(
            queue=run.observers["completions"],
            exchange=run.prefix,
            routing_key=run.topic("completions") + ":" + run.prefix + "sender",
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

    @patch("run.Live.exists", return_value=False)
    @patch("run.sp.run", side_effect=OSError)
    @patch("run.Live.channel")
    def test_partial_create(self, channel, command, exists):
        run = Live(options(["smoke", "--run", *self.args]))
        run.ca = run.work / "dc1.yml"
        with self.assertRaises(OSError):
            run.provision()
        run.finish()
        self.assertEqual(command.call_count, 1)
        ch = channel.return_value.__enter__.return_value
        self.assertEqual(
            [call.kwargs["queue"] for call in ch.queue_delete.call_args_list],
            [q for kind, q in run.owned if kind == "queue"],
        )
        ch.exchange_delete.assert_called_once_with(exchange=run.prefix)

    @patch("run.Live.exists", return_value=True)
    @patch("run.Live.channel")
    def test_collision(self, channel, exists):
        run = Live(options(["smoke", "--run", *self.args]))
        with self.assertRaisesRegex(RuntimeError, "collision"):
            run.provision()
        run.finish()
        channel.assert_not_called()

    @patch("run.Live.channel")
    def test_keep_topics(self, channel):
        run = Live(options(["smoke", "--keep-topics", *self.args]))
        run.owned = [("queue", run.topic("image"))]
        run.finish()
        channel.assert_not_called()

    @patch("run.Live.channel")
    def test_cleanup_continues(self, channel):
        run = Live(options(["smoke", "--run", *self.args]))
        run.owned = [("queue", run.topic(n)) for n in ("first", "second", "third")]
        run.close = Mock(side_effect=OSError)
        ch = channel.return_value.__enter__.return_value
        ch.queue_delete.side_effect = [
            OSError,
            pika.exceptions.ChannelClosedByBroker(404, "missing"),
            None,
        ]
        with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
            run.finish()
        rows = [
            json.loads(line)
            for line in (run.work / "cleanup.jsonl").read_text().splitlines()
        ]
        self.assertEqual([r["deleted"] for r in rows], [False, True, True])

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
        with (
            patch("run.sp.run"),
            patch("run.time.sleep"),
            self.assertRaisesRegex(RuntimeError, "post-generation liveness"),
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

    def test_wire_formats(self):
        metadata = json.dumps([[65], [["tt-id", [65]]], 123]).encode()
        frame = len(metadata).to_bytes(4, "big") + metadata + b"body"
        record = decode_message("image", None, frame)
        self.assertEqual(record, (b"A", {"tt-id": "A"}, b"body"))
        with self.assertRaisesRegex(RuntimeError, "invalid portal frame"):
            decode_message("image", None, frame[:6])
        props = pika.BasicProperties(message_id="A")
        self.assertEqual(decode_message("dead", props, b"{}"), (b"A", {}, b"{}"))

    @patch("run.Live.exists", return_value=False)
    @patch("run.sp.run")
    @patch("run.Live.channel")
    def test_observers_leave_source_queues_untouched(self, channel, command, exists):
        run = Live(options(["dlq", "--run", *self.args]))
        run.ca = run.work / "dc1.yml"
        run.provision()
        ch = channel.return_value.__enter__.return_value
        ch.queue_bind.assert_any_call(
            queue=run.observers["completions"],
            exchange=run.prefix,
            routing_key=run.topic("completions") + ":" + run.prefix + "sender",
        )
        ch.basic_get.return_value = (None, None, None)
        run.records("image")
        ch.basic_get.assert_called_once_with(
            queue=run.observers["image"], auto_ack=True
        )
        self.assertNotEqual(run.topic("image"), run.observers["image"])


if __name__ == "__main__":
    unittest.main()
