# SPDX-License-Identifier: Apache-2.0
#
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The device worker's slots loop: a runner with several device groups serves
one request per group, dequeuing only while a group is free."""

import threading
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import device_workers.device_worker as worker
import pytest
from config.constants import SHUTDOWN_SIGNAL, CanaryProbeRequest

WAIT = 5.0
# (thread, runner, task queue) of each worker loop a test starts; the exits
# fixture stops them
_STARTED = []


class _TaskQueue:
    """The shared task queue: what each get_many asked for is recorded."""

    def __init__(self, items=()):
        self.items = deque(items)
        self.lock = threading.Lock()
        self.asked = []

    def put(self, item):
        with self.lock:
            self.items.append(item)

    def get_many(self, max_messages_to_get, block, timeout):
        self.asked.append(max_messages_to_get)
        with self.lock:
            if self.items:
                return [
                    self.items.popleft()
                    for _ in range(min(max_messages_to_get, len(self.items)))
                ]
        time.sleep(0.01)
        return []


class _Queue:
    def __init__(self):
        self.items = []
        self.closed = False

    def put(self, item, *args, **kwargs):
        self.items.append(item)

    def close(self):
        self.closed = True

    def join_thread(self):
        pass


class _Runner:
    """Two groups; each request blocks until the test releases it."""

    slots = 2

    def __init__(self):
        self.release = {}
        self.running = set()
        self.most_running = 0
        self.lock = threading.Lock()
        self.errors = {}
        self.probes = []
        self.closed = False
        self.stopped = threading.Event()

    def run(self, requests, slot):
        (request,) = requests
        task = request._task_id
        with self.lock:
            self.running.add(slot)
            self.most_running = max(self.most_running, len(self.running))
        try:
            release = self.release.setdefault(task, threading.Event())
            if self.stopped.is_set():
                release.set()
            release.wait(WAIT)
            if task in self.errors:
                raise self.errors[task]
            return [f"image {task} on {slot}"]
        finally:
            with self.lock:
                self.running.discard(slot)

    def health_check(self, deep=False):
        self.probes.append((deep, set(self.running)))
        return True

    def close_device(self):
        self.closed = True

    def done(self, task):
        self.release.setdefault(task, threading.Event()).set()

    def stop(self):
        """Every request returns at once, held or still to come."""
        self.stopped.set()
        for release in list(self.release.values()):
            release.set()


def _request(task):
    return SimpleNamespace(_task_id=task, stream=False)


class _Exited(BaseException):
    pass


@pytest.fixture
def exits(monkeypatch):
    calls = []

    def _exit(code):
        calls.append(code)
        raise _Exited()

    monkeypatch.setattr(worker.os, "_exit", _exit)
    monkeypatch.setattr(
        worker, "settings", SimpleNamespace(flux3_dp_slot_deadline_seconds=WAIT * 2)
    )
    yield calls
    # Stop every worker the test started while os._exit is still the stub: a
    # loop or deadline timer left running would reach the real one later.
    started = list(_STARTED)
    _STARTED.clear()
    for thread, runner, tasks in started:
        runner.stop()
        tasks.put(SHUTDOWN_SIGNAL)
    for thread, _, _ in started:
        thread.join(WAIT)


def _start(runner, tasks, worker_id="0"):
    results, errors = _Queue(), _Queue()
    loop = Mock()
    thread = threading.Thread(
        target=worker._serve_slots,
        args=(
            runner,
            runner.slots,
            worker_id,
            tasks,
            results,
            errors,
            None,
            loop,
            Mock(),
        ),
        daemon=True,
    )
    thread.start()
    _STARTED.append((thread, runner, tasks))
    return thread, results, errors


def _until(condition):
    deadline = time.monotonic() + WAIT
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_two_groups_render_at_once_and_a_third_request_waits(exits):
    runner = _Runner()
    tasks = _TaskQueue([_request("a"), _request("b"), _request("c")])
    thread, results, errors = _start(runner, tasks)
    _until(lambda: len(runner.running) == 2)
    assert [item._task_id for item in tasks.items] == ["c"]  # still shared
    assert set(tasks.asked) == {1}
    runner.done("a")
    _until(lambda: len(results.items) == 1 and not tasks.items)
    runner.done("b")
    runner.done("c")
    _until(lambda: len(results.items) == 3)
    tasks.put(SHUTDOWN_SIGNAL)
    thread.join(WAIT)
    assert not thread.is_alive() and runner.closed
    assert runner.most_running == 2
    assert {task for _, task, _ in results.items} == {"a", "b", "c"}
    assert errors.items == [] and exits == []


def test_a_second_worker_takes_what_the_first_cannot_hold(exits):
    first, second = _Runner(), _Runner()
    tasks = _TaskQueue([_request(task) for task in "abcd"])
    _start(first, tasks, "0")
    _until(lambda: len(first.running) == 2)
    _start(second, tasks, "1")
    _until(lambda: len(second.running) == 2)
    assert not tasks.items
    for task in "abcd":
        first.done(task)
        second.done(task)


def test_shutdown_waits_for_the_busy_groups(exits):
    runner = _Runner()
    tasks = _TaskQueue([_request("a"), SHUTDOWN_SIGNAL])
    thread, results, _ = _start(runner, tasks)
    _until(lambda: not tasks.items)
    time.sleep(0.1)
    assert thread.is_alive() and not runner.closed
    runner.done("a")
    thread.join(WAIT)
    assert runner.closed and [task for _, task, _ in results.items] == ["a"]


def test_a_request_error_fails_only_its_job(exits):
    runner = _Runner()
    runner.errors["bad"] = ValueError("an input could not be decoded")
    tasks = _TaskQueue([_request("bad"), _request("good")])
    _, results, errors = _start(runner, tasks)
    runner.done("bad")
    runner.done("good")
    _until(lambda: results.items and errors.items)
    assert [task for _, task, _ in errors.items] == ["bad"]
    assert [task for _, task, _ in results.items] == ["good"]
    assert exits == []


def test_a_device_error_fails_every_held_job_and_exits(exits):
    runner = _Runner()
    runner.errors["bad"] = RuntimeError("TT_FATAL")
    tasks = _TaskQueue([_request("bad"), _request("sibling")])
    _, results, errors = _start(runner, tasks)
    _until(lambda: len(runner.running) == 2)
    runner.done("bad")
    _until(lambda: exits)
    assert exits == [1] and errors.closed and results.closed
    assert {task for _, task, _ in errors.items} == {"bad", "sibling"}
    assert "TT_FATAL" in errors.items[0][2]
    runner.done("sibling")


def test_a_hung_group_fails_every_held_job_and_exits(exits, monkeypatch):
    monkeypatch.setattr(
        worker, "settings", SimpleNamespace(flux3_dp_slot_deadline_seconds=0.2)
    )
    runner = _Runner()
    tasks = _TaskQueue([_request("hung"), _request("sibling")])
    _, results, errors = _start(runner, tasks)
    _until(lambda: exits)
    assert exits == [1]
    assert {task for _, task, _ in errors.items} == {"hung", "sibling"}
    assert "passed its deadline" in errors.items[0][2]
    runner.done("hung")
    runner.done("sibling")


def test_a_deep_probe_asks_the_runner_without_taking_the_groups(exits):
    runner = _Runner()
    probe = CanaryProbeRequest(deep=True)
    tasks = _TaskQueue([_request("a")])
    _, results, _ = _start(runner, tasks)
    _until(lambda: runner.running == {0})
    tasks.put(probe)
    tasks.put(_request("b"))
    _until(lambda: results.items and len(runner.running) == 2)
    # answered while "a" renders, and "b" did not wait for it
    assert [(task, value) for _, task, value in results.items] == [
        (probe._task_id, True)
    ]
    assert runner.probes == [(True, {0})]  # asked while "a" renders on slot 0
    runner.done("a")
    runner.done("b")
    _until(lambda: len(results.items) == 3)


class _KillableRunner(_Runner):
    def __init__(self):
        super().__init__()
        self.killed_before_exit = None

    def kill(self):
        self.killed_before_exit = not self.exits


def test_an_exit_kills_the_runners_processes_first(exits):
    runner = _KillableRunner()
    runner.exits = exits
    runner.errors["bad"] = RuntimeError("TT_FATAL")
    _, _, errors = _start(runner, _TaskQueue([_request("bad")]))
    runner.done("bad")
    _until(lambda: exits)
    assert runner.killed_before_exit is True
    assert {task for _, task, _ in errors.items} == {"bad"}


def test_a_degraded_runner_drains_then_exits(exits):
    runner = _Runner()
    runner.degraded = False
    tasks = _TaskQueue([_request("a"), _request("b"), _request("c")])
    _, results, errors = _start(runner, tasks)
    _until(lambda: len(runner.running) == 2)
    runner.degraded = True  # a group died while "a" and "b" render
    runner.done("a")
    time.sleep(0.2)
    assert [item._task_id for item in tasks.items] == ["c"]  # no more dequeued
    assert exits == []  # "b" still renders
    runner.done("b")
    _until(lambda: exits)
    assert exits == [1]
    assert {task for _, task, _ in results.items} == {"a", "b"}
    assert errors.items == []  # it held nothing when it exited


def test_an_exiting_worker_reports_a_request_once(exits):
    runner = _KillableRunner()
    runner.exits = exits
    runner.errors["bad"] = RuntimeError("TT_FATAL")
    # once the exit has begun, the sibling fails as its group dies with it
    runner.errors["sibling"] = ValueError("group process 0 died (EOFError)")
    tasks = _TaskQueue([_request("bad"), _request("sibling")])
    _, _, errors = _start(runner, tasks)
    _until(lambda: len(runner.running) == 2)
    runner.done("bad")
    _until(lambda: exits)
    runner.done("sibling")
    _until(lambda: len(errors.items) >= 2)
    time.sleep(0.2)  # a second report of either would land by now
    assert sorted(task for _, task, _ in errors.items) == ["bad", "sibling"]


class _SiblingFailsOnKill(_KillableRunner):
    """kill() ends the sibling's group: its ValueError lands, and its slot
    thread finishes, before the exit goes on."""

    def kill(self):
        super().kill()
        self.done("sibling")
        _until(lambda: "sibling" in self.finished)
        time.sleep(0.2)  # its slot thread's except and finally run too


def test_a_request_failing_while_the_exit_kills_is_reported_once(exits):
    runner = _SiblingFailsOnKill()
    runner.exits = exits
    runner.finished = set()
    runner.errors["bad"] = RuntimeError("TT_FATAL")
    runner.errors["sibling"] = ValueError("group process 0 died (EOFError)")
    run = runner.run

    def tracked(requests, slot):
        try:
            return run(requests, slot)
        finally:
            runner.finished.add(requests[0]._task_id)

    runner.run = tracked
    tasks = _TaskQueue([_request("bad"), _request("sibling")])
    _, _, errors = _start(runner, tasks)
    _until(lambda: len(runner.running) == 2)
    runner.done("bad")
    _until(lambda: exits)
    _until(lambda: len(errors.items) >= 2)
    time.sleep(0.2)  # a second report of either would land by now
    assert sorted(task for _, task, _ in errors.items) == ["bad", "sibling"]


class _StalledQueue(_Queue):
    """An error queue whose reader stalls: the flush never returns."""

    def __init__(self):
        super().__init__()
        self.stalled = threading.Event()

    def join_thread(self):
        self.stalled.wait(WAIT)


def test_an_exit_whose_flush_stalls_still_ends_the_process(exits, monkeypatch):
    monkeypatch.setattr(worker, "EXIT_FLUSH_SECONDS", 0.3)
    runner = _Runner()
    runner.errors["bad"] = RuntimeError("TT_FATAL")
    tasks = _TaskQueue([_request("bad"), _request("sibling")])
    errors = _StalledQueue()
    loop_thread = threading.Thread(
        target=worker._serve_slots,
        args=(runner, 2, "0", tasks, _Queue(), errors, None, Mock(), Mock()),
        daemon=True,
    )
    loop_thread.start()
    _until(lambda: len(runner.running) == 2)
    runner.done("bad")
    t0 = time.monotonic()
    _until(lambda: exits)
    assert time.monotonic() - t0 < 2  # the cap, not the stalled flush
    # no request is dequeued while the worker exits
    tasks.put(_request("late"))
    time.sleep(0.4)
    assert [item._task_id for item in tasks.items] == ["late"]
    errors.stalled.set()
    runner.done("sibling")


def test_an_exit_flushes_the_results_already_sent(exits):
    runner = _Runner()
    runner.errors["bad"] = RuntimeError("TT_FATAL")
    tasks = _TaskQueue([_request("bad"), _request("good")])
    _, results, errors = _start(runner, tasks)
    _until(lambda: len(runner.running) == 2)
    runner.done("good")
    _until(lambda: results.items)
    runner.done("bad")
    _until(lambda: exits)
    assert results.closed and errors.closed


def test_a_shallow_probe_answers_without_waiting_for_busy_groups(exits):
    runner = _Runner()
    probe = CanaryProbeRequest()
    tasks = _TaskQueue([_request("a"), probe])
    _, results, _ = _start(runner, tasks)
    _until(lambda: results.items)
    # answered while "a" still renders
    assert [(task, value) for _, task, value in results.items] == [
        (probe._task_id, True)
    ]
    assert [deep for deep, _ in runner.probes] == [False]
    runner.done("a")
    _until(lambda: len(results.items) == 2)


def test_a_hung_deep_probe_ends_the_worker(exits, monkeypatch):
    monkeypatch.setattr(
        worker, "settings", SimpleNamespace(flux3_dp_slot_deadline_seconds=0.2)
    )
    runner = _Runner()
    hang = threading.Event()
    runner.health_check = lambda deep=False: hang.wait(WAIT)
    _start(runner, _TaskQueue([CanaryProbeRequest(deep=True)]))
    _until(lambda: exits)
    assert exits == [1]
    hang.set()
