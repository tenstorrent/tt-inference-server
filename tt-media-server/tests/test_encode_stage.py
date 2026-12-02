# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

import queue
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from config.constants import ModelServices
from device_workers.encode_stage import EncodeStage

_TIMEOUT_S = 5.0


@pytest.fixture
def video_manager():
    manager = MagicMock()
    manager.export_to_mp4.side_effect = lambda frames: (
        f"/tmp/{int(frames[0, 0, 0, 0])}.mp4"
    )
    manager.export_to_mp4_with_audio.return_value = "/tmp/av.mp4"
    with patch("utils.video_manager.VideoManager", return_value=manager):
        yield manager


def _frames(tag: int):
    frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    frames[0, 0, 0, 0] = tag
    return frames


def _drain(q, n):
    return [q.get(timeout=_TIMEOUT_S) for _ in range(n)]


class TestEncodeStage:
    def test_results_in_submission_order(self, video_manager):
        results, errors = queue.Queue(), queue.Queue()
        stage = EncodeStage("w0", results, errors)
        for tag in (1, 2, 3):
            stage.submit(f"t{tag}", _frames(tag))
        stage.close()
        assert _drain(results, 3) == [
            ("w0", "t1", "/tmp/1.mp4"),
            ("w0", "t2", "/tmp/2.mp4"),
            ("w0", "t3", "/tmp/3.mp4"),
        ]
        assert errors.empty()

    def test_existing_path_passes_through(self, video_manager):
        results = queue.Queue()
        stage = EncodeStage("w0", results, queue.Queue())
        stage.submit("t", "/already/exported.mp4")
        stage.close()
        assert results.get(timeout=_TIMEOUT_S) == ("w0", "t", "/already/exported.mp4")
        video_manager.export_to_mp4.assert_not_called()

    def test_encode_error_goes_to_error_queue_and_stage_continues(self, video_manager):
        video_manager.export_to_mp4.side_effect = [
            RuntimeError("ffmpeg died"),
            "/ok.mp4",
        ]
        results, errors = queue.Queue(), queue.Queue()
        stage = EncodeStage("w0", results, errors)
        stage.submit("bad", _frames(1))
        stage.submit("good", _frames(2))
        stage.close()
        worker_id, task_id, message = errors.get(timeout=_TIMEOUT_S)
        assert (worker_id, task_id) == ("w0", "bad")
        assert "ffmpeg died" in message
        assert results.get(timeout=_TIMEOUT_S) == ("w0", "good", "/ok.mp4")

    def test_close_drains_queued_jobs(self, video_manager):
        gate = threading.Event()

        def slow_export(frames):
            gate.wait(_TIMEOUT_S)
            return "/slow.mp4"

        video_manager.export_to_mp4.side_effect = slow_export
        results = queue.Queue()
        stage = EncodeStage("w0", results, queue.Queue())
        for tag in range(3):
            stage.submit(f"t{tag}", _frames(tag))
        threading.Timer(0.1, gate.set).start()
        stage.close()
        assert [r[1] for r in _drain(results, 3)] == ["t0", "t1", "t2"]

    def test_submit_blocks_when_encoder_is_behind(self, video_manager):
        gate = threading.Event()
        video_manager.export_to_mp4.side_effect = lambda frames: gate.wait(_TIMEOUT_S)
        stage = EncodeStage("w0", queue.Queue(), queue.Queue())
        # Taken by the encoder thread.
        stage.submit("t0", _frames(0))
        stage.submit("t1", _frames(1))
        # Queue now full.
        stage.submit("t2", _frames(2))
        blocked = threading.Thread(target=stage.submit, args=("t3", _frames(3)))
        blocked.start()
        blocked.join(0.2)
        assert blocked.is_alive()
        gate.set()
        blocked.join(_TIMEOUT_S)
        assert not blocked.is_alive()
        stage.close()


class TestForRunner:
    def _settings(self, service=ModelServices.VIDEO.value, enabled=True):
        return SimpleNamespace(model_service=service, video_async_encode=enabled)

    def test_video_runner_gets_stage_and_export_turned_off(self):
        runner = SimpleNamespace(export_in_runner=True)
        stage = EncodeStage.for_runner(
            runner, self._settings(), "w0", queue.Queue(), queue.Queue()
        )
        assert stage is not None
        assert runner.export_in_runner is False
        stage.close()

    def test_disabled(self):
        runner = SimpleNamespace(export_in_runner=True)
        assert (
            EncodeStage.for_runner(
                runner, self._settings(enabled=False), "w0", None, None
            )
            is None
        )
        assert runner.export_in_runner is True

    def test_not_video(self):
        runner = SimpleNamespace(export_in_runner=True)
        settings = self._settings(service=ModelServices.IMAGE.value)
        assert EncodeStage.for_runner(runner, settings, "w0", None, None) is None
        assert runner.export_in_runner is True


class TestImages:
    def test_image_runner_gets_stage_and_defers_its_finish(self):
        runner = SimpleNamespace(
            encodes_images_off_thread=True, defer_image_finish=False
        )
        settings = SimpleNamespace(
            model_service=ModelServices.IMAGE.value, video_async_encode=False
        )
        stage = EncodeStage.for_runner(
            runner, settings, "w0", queue.Queue(), queue.Queue()
        )
        assert stage is not None
        assert runner.defer_image_finish is True
        stage.close()

    def test_pending_image_is_finished_and_encoded_in_order(self):
        from domain.image_output import EncodedImage, PendingImage
        from PIL import Image

        results, errors = queue.Queue(), queue.Queue()
        stage = EncodeStage("w0", results, errors)
        finished = []

        def finish(color):
            def run():
                finished.append(color)
                return Image.new("RGB", (64, 32), color)

            return run

        stage.submit("a", PendingImage(finish("red"), "jpeg"))
        stage.submit("b", PendingImage(Image.new("RGB", (8, 8), "blue"), "png"))
        stage.close()
        (_, task_a, a), (_, task_b, b) = results.get_nowait(), results.get_nowait()
        assert (task_a, task_b) == ("a", "b") and errors.empty()
        assert finished == ["red"]
        assert isinstance(a, EncodedImage) and (a.format, a.width, a.height) == (
            "jpeg",
            64,
            32,
        )
        assert a.data[:2] == b"\xff\xd8"  # JPEG
        assert b.data[:8] == b"\x89PNG\r\n\x1a\n"

    def test_not_an_image_runner(self):
        runner = SimpleNamespace(encodes_images_off_thread=None)
        settings = SimpleNamespace(
            model_service=ModelServices.IMAGE.value, video_async_encode=False
        )
        assert EncodeStage.for_runner(runner, settings, "w0", None, None) is None
