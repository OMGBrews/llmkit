"""Records lost before a sink write leave a marker in the log folder.

Delivery counts every record it loses before any write (a full queue, closed
or unavailable delivery, a stopped worker, an exit drain that timed out, a
failed preparation) under a reason, and the built-in sink's next successful
write in the same installation turns those counts into ``index.jsonl`` marker
lines: no ``file``, no record payload, one line per reason. These tests pin
each loss path, the payload-free shape, the no-loss folder that reads exactly
as before, and the hand-over's containment.

Most tests drive their own :class:`_Delivery`, so the process-wide worker other
tests share is never closed, filled or stopped. The end-to-end overflow cases
run in fresh interpreters, because a delivery policy freezes at the first
managed admission.
"""

from __future__ import annotations

import contextvars
import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import cast

import pytest

from llmkit import LLMCallRecord, configure_llm_logging, get_logging_health
from llmkit.logging import INDEX_FILENAME, LocalYamlLogSink, _delivery, registry, write_llm_log
from llmkit.logging._health import HealthState, WriteOutcome
from llmkit.logging.sink import LogSink
from tests._support import make_record
from tests.logging._record_disk import INDEX_KEYS, MARKER_KEYS, read_disk, read_markers

_ROOT = Path(__file__).resolve().parents[2]
_SECRET = "do-not-write-this-dropped-prompt"

_QUEUE_FULL = "log delivery queue full"
_CLOSED = "log delivery closed or unavailable"
_WORKER_STOPPED = "log delivery worker stopped"
_DRAIN_TIMED_OUT = "exit drain timed out"
_PREPARATION_FAILED = "record preparation failed"


class _Stop(BaseException):
    """A sink failure fatal enough to stop the delivery worker."""


class _Gate:
    """A ``transform`` that holds the worker in each write until released."""

    def __init__(self, *, then_raise: BaseException | None = None) -> None:
        self.entered: threading.Event = threading.Event()
        self.release: threading.Event = threading.Event()
        self.then_raise: BaseException | None = then_raise

    def __call__(self, record: LLMCallRecord) -> LLMCallRecord:
        self.entered.set()
        _ = self.release.wait(5)
        if self.then_raise is not None:
            raise self.then_raise
        return record


@pytest.fixture
def restore_sink() -> Iterator[None]:
    previous = registry.get_log_sink()
    try:
        yield
    finally:
        configure_llm_logging(previous)


def _secret_record(label: str = "lost") -> LLMCallRecord:
    return make_record(label=label, prompt=[{"role": "user", "content": _SECRET}])


def _submit(delivery: _delivery._Delivery, record: LLMCallRecord) -> _delivery.Receipt | None:
    return delivery.submit(record, contextvars.copy_context())


def _losses(markers: list[dict[str, object]]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for marker in markers:
        reason = cast("str", marker["reason"])
        totals[reason] = totals.get(reason, 0) + cast("int", marker["dropped"])
    return totals


def _folder_text(log_dir: Path) -> str:
    return "".join(path.read_text(encoding="utf-8") for path in sorted(log_dir.rglob("*")))


def _pending(health: HealthState) -> dict[str, int]:
    """Read the unmarked tally without consuming it."""
    taken = health.take_unmarked_losses()
    health.restore_unmarked_losses(taken)
    return taken


# 1. Each loss path, marked by the next successful write.


@pytest.mark.usefixtures("restore_sink")
def test_queue_full_drop_is_marked_by_the_next_managed_write(tmp_path: Path) -> None:
    configure_llm_logging(LocalYamlLogSink(log_dir=tmp_path))
    delivery = _delivery._Delivery()
    delivery.reservations = delivery.policy.queue_capacity
    assert _submit(delivery, _secret_record()) is None
    assert _submit(delivery, _secret_record()) is None
    assert get_logging_health().dropped == 2
    # Nothing was written for the drops themselves.
    assert not (tmp_path / INDEX_FILENAME).exists()

    delivery.reservations = 0
    assert _submit(delivery, make_record(label="kept")) is not None
    assert delivery.flush(5)

    [record] = read_disk(tmp_path)
    assert record.index["label"] == "kept"
    [marker] = read_markers(tmp_path)
    assert (marker["dropped"], marker["reason"]) == (2, _QUEUE_FULL)
    # The record's line comes first; its write carried the marker.
    lines = (tmp_path / INDEX_FILENAME).read_text(encoding="utf-8").splitlines()
    assert "file" in json.loads(lines[0]) and "file" not in json.loads(lines[1])
    assert _SECRET not in _folder_text(tmp_path)


@pytest.mark.usefixtures("restore_sink")
def test_closed_delivery_is_marked_only_by_a_later_direct_write(tmp_path: Path) -> None:
    """Closed delivery has no later managed write; a direct write carries it."""
    configure_llm_logging(LocalYamlLogSink(log_dir=tmp_path))
    delivery = _delivery._Delivery()
    delivery.closed = True
    for _ in range(3):
        assert _submit(delivery, _secret_record()) is None
    assert read_markers(tmp_path) == []

    assert write_llm_log(make_record(label="direct")) is not None
    [marker] = read_markers(tmp_path)
    assert (marker["dropped"], marker["reason"]) == (3, _CLOSED)
    assert get_logging_health().dropped == 3


@pytest.mark.usefixtures("restore_sink")
def test_late_drop_after_preparation_is_marked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delivery closing while a record is being prepared drops it late."""
    configure_llm_logging(LocalYamlLogSink(log_dir=tmp_path))
    delivery = _delivery._Delivery()
    snapshot = _delivery._snapshot_record

    def closing_snapshot(record: LLMCallRecord) -> LLMCallRecord:
        delivery.closed = True
        return snapshot(record)

    monkeypatch.setattr(_delivery, "_snapshot_record", closing_snapshot)
    assert _submit(delivery, _secret_record()) is None
    health = get_logging_health()
    assert (health.dropped, health.queued) == (1, 0)
    assert read_markers(tmp_path) == []
    assert write_llm_log(make_record()) is not None
    assert _losses(read_markers(tmp_path)) == {_CLOSED: 1}


@pytest.mark.usefixtures("restore_sink")
def test_records_behind_a_stopped_worker_are_marked_by_a_later_direct_write(
    tmp_path: Path,
) -> None:
    gate = _Gate(then_raise=_Stop())
    configure_llm_logging(LocalYamlLogSink(log_dir=tmp_path, transform=gate))
    delivery = _delivery._Delivery()
    assert _submit(delivery, make_record(label="stops")) is not None
    assert gate.entered.wait(5)
    queued = [_submit(delivery, _secret_record()) for _ in range(2)]
    gate.release.set()
    for receipt in queued:
        assert receipt is not None and receipt.done.wait(5)
    thread = delivery.thread
    assert thread is not None
    thread.join(5)
    assert delivery.unavailable
    assert get_logging_health().dropped == 2
    assert read_markers(tmp_path) == []

    # The stopped worker cannot carry them; a later direct write in the same
    # installation can, once the gate lets records through.
    gate.then_raise = None
    assert write_llm_log(make_record(label="direct")) is not None
    assert _losses(read_markers(tmp_path)) == {_WORKER_STOPPED: 2}
    assert _SECRET not in _folder_text(tmp_path)


@pytest.mark.usefixtures("restore_sink")
def test_exit_drain_timeout_is_marked_by_the_write_still_in_flight(tmp_path: Path) -> None:
    gate = _Gate()
    configure_llm_logging(LocalYamlLogSink(log_dir=tmp_path, transform=gate))
    delivery = _delivery._Delivery()
    assert _submit(delivery, make_record(label="active")) is not None
    assert gate.entered.wait(5)
    assert _submit(delivery, _secret_record()) is not None
    assert delivery.flush(0.01, terminal=True) is False
    assert get_logging_health().dropped == 1
    assert read_markers(tmp_path) == []
    gate.release.set()
    thread = delivery.thread
    assert thread is not None
    thread.join(5)

    [record] = read_disk(tmp_path)
    assert record.index["label"] == "active"
    assert _losses(read_markers(tmp_path)) == {_DRAIN_TIMED_OUT: 1}
    assert _SECRET not in _folder_text(tmp_path)


@pytest.mark.usefixtures("restore_sink")
def test_preparation_failure_is_marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    configure_llm_logging(LocalYamlLogSink(log_dir=tmp_path))
    delivery = _delivery._Delivery()

    def failing_snapshot(record: LLMCallRecord) -> LLMCallRecord:
        del record
        raise RuntimeError(_SECRET)

    with monkeypatch.context() as patched:
        patched.setattr(_delivery, "_snapshot_record", failing_snapshot)
        assert _submit(delivery, _secret_record()) is None
    health = get_logging_health()
    assert (health.preparation_failed, health.failed, health.dropped) == (1, 1, 0)
    assert read_markers(tmp_path) == []

    assert _submit(delivery, make_record(label="kept")) is not None
    assert delivery.flush(5)
    assert _losses(read_markers(tmp_path)) == {_PREPARATION_FAILED: 1}
    assert _SECRET not in _folder_text(tmp_path)


@pytest.mark.usefixtures("restore_sink")
def test_worker_start_failure_is_marked_only_by_a_later_direct_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_llm_logging(LocalYamlLogSink(log_dir=tmp_path))
    delivery = _delivery._Delivery()

    def refuse(self: threading.Thread) -> None:
        del self
        raise RuntimeError("cannot start thread")

    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", refuse)
        assert _submit(delivery, _secret_record()) is None
    assert delivery.unavailable
    assert _submit(delivery, _secret_record()) is None
    health = get_logging_health()
    assert (health.preparation_failed, health.dropped) == (1, 1)
    assert read_markers(tmp_path) == []

    assert write_llm_log(make_record(label="direct")) is not None
    assert _losses(read_markers(tmp_path)) == {_PREPARATION_FAILED: 1, _CLOSED: 1}


@pytest.mark.usefixtures("restore_sink")
def test_two_reasons_go_out_in_one_write_and_are_never_marked_twice(tmp_path: Path) -> None:
    configure_llm_logging(LocalYamlLogSink(log_dir=tmp_path))
    delivery = _delivery._Delivery()
    delivery.reservations = delivery.policy.queue_capacity
    assert _submit(delivery, _secret_record()) is None
    delivery.reservations = 0
    delivery.closed = True
    assert _submit(delivery, _secret_record()) is None
    assert _submit(delivery, _secret_record()) is None

    writes: list[Mapping[str, int]] = []
    sink = cast("LocalYamlLogSink", registry.get_log_sink())
    original = sink.write_drop_markers

    def counting(folder: Path, losses: Mapping[str, int]) -> Exception | None:
        writes.append(dict(losses))
        return original(folder, losses)

    sink.write_drop_markers = counting
    for label in ("first", "second", "third"):
        assert write_llm_log(make_record(label=label)) is not None

    assert writes == [{_QUEUE_FULL: 1, _CLOSED: 2}]
    markers = read_markers(tmp_path)
    assert [(m["reason"], m["dropped"]) for m in markers] == [(_QUEUE_FULL, 1), (_CLOSED, 2)]
    assert len({m["timestamp"] for m in markers}) == 1
    health = get_logging_health()
    assert sum(_losses(markers).values()) == health.dropped == 3


# 2. What a marker is, and what a folder without losses looks like.


@pytest.mark.usefixtures("restore_sink")
def test_marker_shape_is_payload_free(tmp_path: Path) -> None:
    configure_llm_logging(LocalYamlLogSink(log_dir=tmp_path))
    delivery = _delivery._Delivery()
    delivery.closed = True
    assert _submit(delivery, _secret_record()) is None
    record_path = write_llm_log(make_record())
    assert record_path is not None

    [marker] = read_markers(tmp_path)
    assert tuple(marker) == MARKER_KEYS
    [record] = read_disk(tmp_path)
    for stamp in ("process_id", "format_version", "llmkit_version"):
        assert marker[stamp] == record.index[stamp]
    assert isinstance(marker["timestamp"], str)
    for absent in ("file", "feature", "label", "call_id", "run_id", "error", "prompt"):
        assert absent not in marker
    assert _SECRET not in (tmp_path / INDEX_FILENAME).read_text(encoding="utf-8")


@pytest.mark.usefixtures("restore_sink")
def test_a_folder_without_losses_has_no_marker_and_no_marker_write(
    tmp_path: Path,
) -> None:
    sink = LocalYamlLogSink(log_dir=tmp_path)
    configure_llm_logging(sink)
    calls: list[Path] = []

    def spy(folder: Path, losses: Mapping[str, int]) -> Exception | None:
        del losses
        calls.append(folder)
        return None

    sink.write_drop_markers = spy
    delivery = _delivery._Delivery()
    for label in ("a", "b", "c"):
        assert _submit(delivery, make_record(label=label)) is not None
    assert delivery.flush(5)
    assert write_llm_log(make_record(label="d")) is not None

    assert calls == []
    records = read_disk(tmp_path)
    assert len(records) == 4
    assert all(tuple(record.index) == INDEX_KEYS for record in records)
    assert read_markers(tmp_path) == []


@pytest.mark.usefixtures("restore_sink")
def test_a_transform_skip_writes_no_marker_and_keeps_the_count(tmp_path: Path) -> None:
    def skip_some(record: LLMCallRecord) -> LLMCallRecord | None:
        return None if record.label == "skip" else record

    configure_llm_logging(LocalYamlLogSink(log_dir=tmp_path, transform=skip_some))
    delivery = _delivery._Delivery()
    delivery.closed = True
    assert _submit(delivery, _secret_record()) is None

    assert write_llm_log(make_record(label="skip")) is None
    assert get_logging_health().skipped == 1
    assert not (tmp_path / INDEX_FILENAME).exists()

    assert write_llm_log(make_record(label="kept")) is not None
    assert _losses(read_markers(tmp_path)) == {_CLOSED: 1}


@pytest.mark.usefixtures("restore_sink")
def test_a_skip_alone_never_writes_a_marker(tmp_path: Path) -> None:
    configure_llm_logging(LocalYamlLogSink(log_dir=tmp_path, transform=lambda record: None))
    for _ in range(3):
        assert write_llm_log(make_record()) is None
    assert get_logging_health().skipped == 3
    assert list(tmp_path.iterdir()) == []


# 3. The hand-over's containment.


@pytest.mark.usefixtures("restore_sink")
def test_a_failed_marker_restores_the_count_without_double_counting(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sink = LocalYamlLogSink(log_dir=tmp_path)
    configure_llm_logging(sink)
    delivery = _delivery._Delivery()
    delivery.closed = True
    for _ in range(2):
        assert _submit(delivery, _secret_record()) is None

    original = sink.write_drop_markers

    def failing_once(folder: Path, losses: Mapping[str, int]) -> Exception | None:
        # The real method, aimed at a folder that cannot hold the index.
        return original(folder / "missing", losses)

    sink.write_drop_markers = failing_once
    before = get_logging_health()
    with caplog.at_level("WARNING", logger="llmkit.logging"):
        assert write_llm_log(make_record(label="first")) is not None
    after = get_logging_health()
    assert read_markers(tmp_path) == []
    # The record counts as an ordinary write; the marker changed no counter.
    assert (after.written, after.failed, after.degraded) == (before.written + 1, 0, 0)
    assert [r for r in caplog.records if "lost-record marker" in r.getMessage()] != []

    sink.write_drop_markers = original
    assert write_llm_log(make_record(label="second")) is not None
    assert write_llm_log(make_record(label="third")) is not None
    assert _losses(read_markers(tmp_path)) == {_CLOSED: 2}


class _OutcomeOnlySink:
    """Reports outcomes like the built-in sink, but cannot write markers."""

    def __init__(self, folder: Path) -> None:
        self.folder: Path = folder

    def write(self, record: LLMCallRecord) -> None:
        _ = self.write_with_outcome(record)

    def write_with_outcome(self, record: LLMCallRecord) -> WriteOutcome:
        del record
        path = self.folder / "record.yaml"
        _ = path.write_text("written\n")
        return WriteOutcome(path=path)


class _MarkerSink(_OutcomeOnlySink):
    def __init__(self, folder: Path, failure: BaseException | None) -> None:
        super().__init__(folder)
        self.failure: BaseException | None = failure
        self.seen: list[dict[str, int]] = []

    def write_drop_markers(self, folder: Path, losses: Mapping[str, int]) -> Exception | None:
        del folder
        self.seen.append(dict(losses))
        if self.failure is not None:
            raise self.failure
        return None


def _installed_with_losses(sink: object, losses: dict[str, int]) -> registry.Installed:
    installed = registry.Installed(sink=cast("LogSink", sink), health=HealthState("builtin"))
    for reason, count in losses.items():
        installed.health.delivery(dropped=count, lost_reason=reason)
    return installed


def test_a_sink_without_the_marker_method_leaves_the_count_pending(tmp_path: Path) -> None:
    sink = _OutcomeOnlySink(tmp_path)
    assert registry._classify(sink) == "builtin"
    installed = _installed_with_losses(sink, {_QUEUE_FULL: 2})
    assert registry.write_installed(make_record(), installed) is not None
    assert _pending(installed.health) == {_QUEUE_FULL: 2}


def test_a_raising_marker_method_is_contained_and_restores(tmp_path: Path) -> None:
    sink = _MarkerSink(tmp_path, RuntimeError("marker broke"))
    installed = _installed_with_losses(sink, {_QUEUE_FULL: 1})
    attempt = registry.WriteAttempt()
    assert registry.write_installed(make_record(), installed, attempt) == tmp_path / "record.yaml"
    health = installed.health.snapshot()
    # The written record is not also counted as a failed one.
    assert (health.written, health.failed) == (1, 0)
    assert attempt.accounted
    assert _pending(installed.health) == {_QUEUE_FULL: 1}


def test_a_base_exception_from_the_marker_restores_then_propagates(tmp_path: Path) -> None:
    sink = _MarkerSink(tmp_path, _Stop())
    installed = _installed_with_losses(sink, {_QUEUE_FULL: 1, _CLOSED: 2})
    attempt = registry.WriteAttempt()
    with pytest.raises(_Stop):
        _ = registry.write_installed(make_record(), installed, attempt)
    # Already counted as written, so the worker will not count it again.
    assert attempt.accounted
    assert installed.health.snapshot().written == 1
    assert _pending(installed.health) == {_QUEUE_FULL: 1, _CLOSED: 2}

    sink.failure = None
    assert registry.write_installed(make_record(), installed) is not None
    assert sink.seen[-1] == {_QUEUE_FULL: 1, _CLOSED: 2}
    assert _pending(installed.health) == {}


def test_drops_do_no_file_io_on_the_callers_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every caller-side loss path only counts: no ``open``, no marker write.

    Covers the admission drops, a failed preparation, a late drop after
    preparation, a worker that fails to start, and the records a terminal
    flush discards on the flushing caller's thread.
    """
    sink = _MarkerSink(tmp_path, None)
    previous = registry.get_log_sink()
    configure_llm_logging(cast("LogSink", sink))
    opened: list[str] = []
    real_open = open

    def watching_open(*args: object, **kwargs: object) -> object:
        opened.append(str(args[0]))
        return real_open(*args, **kwargs)  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownVariableType]  # transparent pass-through spy

    def failing_snapshot(record: LLMCallRecord) -> LLMCallRecord:
        del record
        raise RuntimeError("cannot snapshot")

    def refuse(self: threading.Thread) -> None:
        del self
        raise RuntimeError("cannot start thread")

    snapshot = _delivery._snapshot_record
    try:
        with monkeypatch.context() as patched:
            patched.setattr("builtins.open", watching_open)
            full = _delivery._Delivery()
            full.reservations = full.policy.queue_capacity
            assert _submit(full, _secret_record()) is None

            closed = _delivery._Delivery()
            closed.closed = True
            assert _submit(closed, _secret_record()) is None

            with monkeypatch.context() as failing:
                failing.setattr(_delivery, "_snapshot_record", failing_snapshot)
                assert _submit(_delivery._Delivery(), _secret_record()) is None

            late = _delivery._Delivery()

            def closing_snapshot(record: LLMCallRecord) -> LLMCallRecord:
                late.closed = True
                return snapshot(record)

            with monkeypatch.context() as closing:
                closing.setattr(_delivery, "_snapshot_record", closing_snapshot)
                assert _submit(late, _secret_record()) is None

            with monkeypatch.context() as unstartable:
                unstartable.setattr(threading.Thread, "start", refuse)
                assert _submit(_delivery._Delivery(), _secret_record()) is None
        assert opened == [] and sink.seen == []

        # A terminal flush discards queued records on the flushing thread.
        gate = threading.Event()
        entered = threading.Event()
        blocking = _MarkerSink(tmp_path, None)
        original = blocking.write_with_outcome

        def held(record: LLMCallRecord) -> WriteOutcome:
            entered.set()
            _ = gate.wait(5)
            return original(record)

        blocking.write_with_outcome = held
        configure_llm_logging(cast("LogSink", blocking))
        draining = _delivery._Delivery()
        assert _submit(draining, make_record(label="active")) is not None
        assert entered.wait(5)
        assert _submit(draining, _secret_record()) is not None
        with monkeypatch.context() as patched:
            patched.setattr("builtins.open", watching_open)
            assert draining.flush(0.01, terminal=True) is False
        assert opened == [] and blocking.seen == []
        assert get_logging_health().dropped == 1
        gate.set()
        thread = draining.thread
        assert thread is not None
        thread.join(5)
        # The write still in flight carried the discarded record's marker.
        assert blocking.seen == [{_DRAIN_TIMED_OUT: 1}]
    finally:
        configure_llm_logging(previous)


# 4. A forked child starts with nothing pending.

_FORK = r"""
import contextvars, json, os, sys
from pathlib import Path
from llmkit import configure_llm_logging
from llmkit.logging import LocalYamlLogSink, _delivery, registry
from tests._support import make_record

def pending():
    health = registry.get_installed().health
    taken = health.take_unmarked_losses()
    health.restore_unmarked_losses(taken)
    return taken

configure_llm_logging(LocalYamlLogSink(log_dir=Path(sys.argv[1])))
delivery = _delivery._Delivery()
delivery.closed = True
assert delivery.submit(make_record(), contextvars.copy_context()) is None
assert pending() == {"log delivery closed or unavailable": 1}
read, write = os.pipe()
pid = os.fork()
if pid == 0:
    code = 1
    try:
        os.close(read)
        os.write(write, json.dumps(pending()).encode())
        code = 0
    finally:
        os._exit(code)
os.close(write)
with os.fdopen(read) as pipe:
    child = json.loads(pipe.read())
_, status = os.waitpid(pid, 0)
assert os.waitstatus_to_exitcode(status) == 0
print(json.dumps({"child": child, "parent": pending()}))
"""


@pytest.mark.skipif(os.name != "posix", reason="fork is POSIX-only")
def test_a_forked_child_starts_with_an_empty_tally(tmp_path: Path) -> None:
    """The child's fresh installation owns none of the parent's losses."""
    result = subprocess.run(
        [sys.executable, "-c", _FORK, str(tmp_path)],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    reported = cast("dict[str, dict[str, int]]", json.loads(result.stdout.strip().splitlines()[-1]))
    assert reported == {"child": {}, "parent": {_CLOSED: 1}}


# 5. The reproduction: overflow through real calls, in a fresh interpreter.

_OVERFLOW = r"""
import asyncio, json, sys, time
from pathlib import Path
from llmkit import (
    LLMClientConfig, LogDeliveryPolicy, Provider, configure_llm_client,
    configure_llm_logging, flush_llm_logs_async, get_logging_health, text_llm_call,
)
from llmkit.logging import LocalYamlLogSink
from llmkit.testing import Reply, install

log_dir, capacity, calls = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])

def slow(record):
    time.sleep(0.05)
    return record

configure_llm_client(lambda: LLMClientConfig(provider=Provider.OLLAMA, model="fake-model"))
configure_llm_logging(
    LocalYamlLogSink(log_dir=log_dir, transform=slow),
    delivery_policy=LogDeliveryPolicy(queue_capacity=capacity),
)

async def main():
    with install(lambda request: Reply.text("answer")):
        await asyncio.gather(*[
            text_llm_call(f"SENTINEL-{i:03d}-prompt", feature="overflow") for i in range(calls)
        ])
    assert await flush_llm_logs_async(timeout=10)

asyncio.run(main())
health = get_logging_health()
print(json.dumps({
    "written": health.written, "dropped": health.dropped, "failed": health.failed,
    "queued": health.queued, "in_flight": health.in_flight,
}))
"""


@pytest.mark.parametrize(("capacity", "calls"), [(2, 20), (1, 8), (4, 30)])
def test_an_overflowing_queue_leaves_markers_that_sum_to_the_drops(
    tmp_path: Path, capacity: int, calls: int
) -> None:
    result = subprocess.run(
        [sys.executable, "-c", _OVERFLOW, str(tmp_path), str(capacity), str(calls)],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    health = cast("dict[str, int]", json.loads(result.stdout.strip().splitlines()[-1]))
    assert (health["failed"], health["queued"], health["in_flight"]) == (0, 0, 0), health
    assert health["dropped"] > 0, health
    assert health["written"] + health["dropped"] == calls, health

    markers = read_markers(tmp_path)
    assert _losses(markers) == {_QUEUE_FULL: health["dropped"]}
    records = read_disk(tmp_path)
    assert len(records) == health["written"]

    # Every prompt carried its own sentinel. Only the written records' appear
    # anywhere in the folder, so no dropped prompt reached it.
    folder = _folder_text(tmp_path)
    found = {i for i in range(calls) if f"SENTINEL-{i:03d}-" in folder}
    in_records = {
        i
        for i in range(calls)
        for record in records
        if f"SENTINEL-{i:03d}-" in record.path.read_text(encoding="utf-8")
    }
    assert found == in_records
    assert len(found) == health["written"]
    assert "SENTINEL" not in (tmp_path / INDEX_FILENAME).read_text(encoding="utf-8")


def test_the_guide_names_the_marker_and_filters_attempts() -> None:
    """The reader's guide tells a cold reader about markers, and its
    failed-calls recipe groups only the lines that are attempts."""
    from llmkit.logging import local_yaml

    text = " ".join(local_yaml._GUIDE_TEXT.format(format_version=1).split())
    assert "A line without `file` counts `dropped` records lost unwritten, for `reason`" in text
    assert "select(.dropped)" in text
    assert "jq -s 'map(select(.file)) | group_by(.call_id)[]" in text
