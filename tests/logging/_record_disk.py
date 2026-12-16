"""Shared scaffolding for the tests that drive a call lane and read the disk.

``test_record_matrix.py`` and ``test_record_redirection.py`` both drive the
five record-writing call lanes through an :mod:`llmkit.testing` fake and then
read what reached the configured sink. Records are delivered by the logging
worker (``llmkit/logging/_delivery.py``), so nothing here reads a directory
before :func:`settle` has flushed delivery and checked that no record was
dropped or failed on the way.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import yaml

from llmkit import (
    NO_RETRY,
    RetryPolicy,
    ToolDefinition,
    configure_llm_logging,
    flush_llm_logs_async,
    get_logging_health,
)
from llmkit import calls as llm_calls
from llmkit.logging import INDEX_FILENAME, LoggingHealth, LogSink, get_log_sink
from llmkit.logging import _delivery as delivery
from llmkit.logging.local_yaml import INDEX_ERROR_MAX_CHARS, INDEX_ERROR_TRUNCATED
from llmkit.testing import Reply, TransportRequest
from tests._support import OkSchema

#: The five lanes that build and hand off a call record. The sync forms run
#: through the same lanes and get no entries of their own.
type Family = Literal["structured", "text", "text_stream", "tool", "tool_stream"]
FAMILIES: tuple[Family, ...] = ("structured", "text", "text_stream", "tool", "tool_stream")

#: The schema each family writes in the header and the ``schema`` key.
SCHEMA: dict[Family, str] = {
    "structured": "OkSchema",
    "text": "text",
    "text_stream": "stream",
    "tool": "tools",
    "tool_stream": "tools-stream",
}

#: The YAML body keys, in ``LocalYamlLogSink.write_with_outcome`` order
#: (``library/src/llmkit/logging/local_yaml.py``). One constant: a key added to
#: or removed from the record changes it here, once.
YAML_KEYS: tuple[str, ...] = (
    "format_version",
    "llmkit_version",
    "timestamp",
    "feature",
    "label",
    "model",
    "provider",
    "transport",
    "schema",
    "run_id",
    "process_id",
    "call_id",
    "attempt",
    "retry",
    "repairs",
    "cache_hit",
    "source_call_id",
    "temperature",
    "max_tokens",
    "reasoning_effort",
    "tools",
    "tool_calls",
    "usage",
    "output_limit",
    "finish_reason",
    "native_finish_reason",
    "requested_service_tier",
    "served_service_tier",
    "duration_ms",
    "queue_wait_ms",
    "first_chunk_ms",
    "approximate_cost",
    "error_type",
    "error",
    "partial_text",
    "response",
    "prompt",
    "requests",
    "questions",
)

#: The ``index.jsonl`` line keys, in ``LocalYamlLogSink._append_index`` order.
INDEX_KEYS: tuple[str, ...] = (
    "file",
    "timestamp",
    "feature",
    "label",
    "model",
    "provider",
    "schema",
    "run_id",
    "call_id",
    "attempt",
    "cache_hit",
    "duration_ms",
    "queue_wait_ms",
    "first_chunk_ms",
    "approximate_cost",
    "error",
    "requested_service_tier",
    "served_service_tier",
    "repairs",
    "error_type",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "process_id",
    "transport",
    "format_version",
    "llmkit_version",
    "retry",
)

#: Every value the ``retry`` key can hold.
RETRY_VALUES: tuple[str | None, ...] = (
    None,
    "retrying",
    "final:attempts_exhausted",
    "final:validation_exhausted",
    "final:not_retryable",
    "final:output_streamed",
    "final:cancelled",
)

#: Index keys that are flat copies of a count in the YAML body's ``usage``.
USAGE_INDEX_KEYS: tuple[str, ...] = ("prompt_tokens", "completion_tokens", "total_tokens")

#: Header line 1, as ``LocalYamlLogSink._summary_header`` builds it.
HEADER_LINE_1 = re.compile(
    r"^# (?P<status>ok|ERROR) \| (?P<feature>[^|/]+)/(?P<label>[^|]+) \| "
    + r"(?P<model>[^|]+) \| (?P<schema>[^|]+) \| (?P<ms>\d+)ms \| "
    + r"\$(?P<cost>\?|[0-9.e+-]+)$"
)

FEATURE = "matrix"
TOOLS = [
    ToolDefinition(
        "lookup",
        "Look a term up.",
        {"type": "object", "properties": {"q": {"type": "string"}}},
    )
]


@dataclass(frozen=True)
class DiskRecord:
    """One record as it reached disk: the YAML file and its index line."""

    path: Path
    header: list[str]
    body: dict[str, object]
    index: dict[str, object]

    @property
    def status(self) -> str:
        match = HEADER_LINE_1.match(self.header[0])
        assert match is not None, self.header[0]
        return match["status"]


def assert_delivery_available() -> None:
    """The delivery worker is not closed or dead.

    A ``BaseException`` from any earlier sink write in this process leaves
    delivery unavailable for good; every later record would then be dropped
    and a cell would fail for a reason that is not its own.
    """
    worker = delivery._delivery
    assert not worker.closed, "log delivery was shut down earlier in this process"
    assert not worker.unavailable, "log delivery died earlier in this process"


@contextmanager
def sink_installed(sink: LogSink | None) -> Generator[None]:
    """Install *sink* (fresh health counters), restoring the previous sink."""
    previous = get_log_sink()
    configure_llm_logging(sink)
    try:
        yield
    finally:
        configure_llm_logging(previous)


def assert_nothing_lost(health: LoggingHealth) -> None:
    """No record was dropped, failed, or left in the queue."""
    assert health.dropped == 0, health
    assert health.unavailable == 0, health
    assert health.failed == 0, health
    assert health.degraded == 0, health
    assert health.preparation_failed == 0, health
    assert health.queued == 0 and health.in_flight == 0, health


async def settle() -> LoggingHealth:
    """Flush delivery, then prove nothing was lost; return the health snapshot."""
    assert await flush_llm_logs_async(timeout=5.0), "log delivery did not settle"
    health = get_logging_health()
    assert_nothing_lost(health)
    return health


#: The lost-record marker line's keys, in ``write_drop_markers`` order.
MARKER_KEYS = ("dropped", "reason", "timestamp", "process_id", "format_version", "llmkit_version")


def _index_lines(log_dir: Path) -> list[dict[str, object]]:
    index_path = log_dir / INDEX_FILENAME
    if not index_path.exists():
        return []
    return [
        cast("dict[str, object]", json.loads(line))
        for line in index_path.read_text(encoding="utf-8").splitlines()
    ]


def read_markers(log_dir: Path) -> list[dict[str, object]]:
    """The lost-record marker lines in *log_dir*'s ``index.jsonl``, in order.

    A marker is the index line kind without ``file``; each one is asserted to
    carry exactly the marker keys, in order.
    """
    markers = [line for line in _index_lines(log_dir) if "file" not in line]
    for marker in markers:
        assert tuple(marker) == MARKER_KEYS, marker
    return markers


def read_disk(log_dir: Path) -> list[DiskRecord]:
    """Every YAML record in *log_dir* paired with its ``index.jsonl`` line.

    Asserts the pairing is one to one: every file has exactly one index line
    and every index line that names a file names one that exists. Lost-record
    markers, the lines without ``file``, are not attempts and are left to
    :func:`read_markers`.
    """
    files = sorted(log_dir.glob("*.yaml"))
    lines = [line for line in _index_lines(log_dir) if "file" in line]
    by_file = {cast("str", line["file"]): line for line in lines}
    assert len(by_file) == len(lines), "two index lines name one file"
    assert sorted(by_file) == [path.name for path in files], (sorted(by_file), files)
    records: list[DiskRecord] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        body = cast("object", yaml.safe_load(text))
        assert isinstance(body, dict), path
        records.append(
            DiskRecord(
                path=path,
                header=text.splitlines()[:2],
                body=cast("dict[str, object]", body),
                index=by_file[path.name],
            )
        )
    return records


def check_contract(record: DiskRecord) -> None:
    """What every record on disk must satisfy, whatever its cell."""
    body = record.body
    assert tuple(body) == YAML_KEYS, (record.path.name, set(body) ^ set(YAML_KEYS))
    assert isinstance(body["requests"], list), body["requests"]
    # Every written entry ends with ``outcome``, ``null`` where none applies.
    for entry in cast("list[object]", body["requests"]):
        assert isinstance(entry, dict), entry
        assert list(cast("dict[str, object]", entry))[-1] == "outcome", entry

    match = HEADER_LINE_1.match(record.header[0])
    assert match is not None, record.header[0]
    assert match["status"] == ("ERROR" if body["error"] else "ok")
    assert (match["feature"], match["label"]) == (body["feature"], body["label"] or "unlabeled")
    assert (match["model"], match["schema"]) == (body["model"], body["schema"])
    assert abs(int(match["ms"]) - cast("float", body["duration_ms"])) <= 1
    cost = body["approximate_cost"]
    assert match["cost"] == ("?" if cost is None else f"{cast('float', cost):.3g}")

    line_2 = (
        f"# {body['timestamp']} | call={cast('str', body['call_id'])[:8]} attempt={body['attempt']}"
    )
    if body["repairs"]:
        line_2 += f" repairs={body['repairs']}"
    if body["cache_hit"]:
        line_2 += " cache=hit"
    if body["retry"] is not None:
        line_2 += f" retry={body['retry']}"
    assert record.header[1] == line_2
    # A successful attempt carries no disposition; a value is always one of
    # the documented ones.
    assert body["error"] is not None or body["retry"] is None, body["retry"]
    assert body["retry"] in RETRY_VALUES, body["retry"]

    assert tuple(record.index) == INDEX_KEYS, set(record.index) ^ set(INDEX_KEYS)
    assert record.index["file"] == record.path.name
    usage = cast("dict[str, object] | None", body["usage"])
    for key in INDEX_KEYS[1:]:
        if key in USAGE_INDEX_KEYS:
            expected = usage.get(key) if usage is not None else None
        elif key == "error" and isinstance(body["error"], str):
            # The index bounds ``error``; the YAML keeps the whole text.
            full = body["error"]
            expected = (
                full
                if len(full) <= INDEX_ERROR_MAX_CHARS
                else full[:INDEX_ERROR_MAX_CHARS] + INDEX_ERROR_TRUNCATED
            )
        else:
            expected = body[key]
        assert record.index[key] == expected, (key, record.index[key], expected)


def fake_answer(request: TransportRequest) -> Reply:
    """A clean answer for whichever family asks."""
    if request.kind == "structured":
        return Reply.json(OkSchema(ok=True))
    return Reply.text("ok")


async def call(
    family: Family,
    *,
    label: str,
    retry: RetryPolicy = NO_RETRY,
    on_result: Callable[[object], Awaitable[None] | None] | None = None,
    after_first: Callable[[], Awaitable[None]] | None = None,
) -> object:
    """Run one call on *family*; a stream is drained and its items returned.

    ``after_first`` runs after the first streamed item and then the stream is
    closed with ``aclose()``: the abandoned-stream shape.
    """
    if family == "structured":
        return await llm_calls.structured_llm_call(
            "hi", OkSchema, feature=FEATURE, label=label, retry=retry, on_result=on_result
        )
    if family == "text":
        return await llm_calls.text_llm_call(
            "hi", feature=FEATURE, label=label, retry=retry, on_result=on_result
        )
    assert on_result is None, f"{family} has no on_result hook"
    if family == "tool":
        return await llm_calls.tool_llm_call("hi", TOOLS, feature=FEATURE, label=label, retry=retry)
    stream = (
        llm_calls.text_llm_call_stream("hi", feature=FEATURE, label=label, retry=retry)
        if family == "text_stream"
        else llm_calls.tool_llm_call_stream("hi", TOOLS, feature=FEATURE, label=label, retry=retry)
    )
    items: list[object] = []
    if after_first is not None:
        items.append(await anext(stream))
        await after_first()
        await stream.aclose()
        return items
    items.extend([item async for item in stream])
    return items
