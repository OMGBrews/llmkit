"""The record format stamps and the repair count the default sink writes.

``format_version`` and ``llmkit_version`` open every YAML body and close every
``index.jsonl`` line, with identical values, so a reader knows which format it
holds before it reads anything else. ``repairs`` counts the requests in one
attempt that re-ask the model about a rejected answer, so a record whose
verdict is ``ok`` still says that its first answer was not usable: in the
YAML body, in the index line, and as a ``repairs=<n>`` suffix on header line 2.
"""

from __future__ import annotations

from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import cast

import pytest

from llmkit import LocalYamlLogSink, RetryPolicy
from llmkit import calls as llm_calls
from llmkit.logging import RECORD_FORMAT_VERSION
from llmkit.logging.local_yaml import _repair_count
from llmkit.logging.record import RequestSnapshot
from llmkit.testing import FakeToolCall, Reply, TransportRequest, install
from tests._support import OkSchema, make_record
from tests.logging._record_disk import (
    FEATURE,
    TOOLS,
    assert_delivery_available,
    call,
    check_contract,
    fake_answer,
    read_disk,
    settle,
    sink_installed,
)

_NO_BACKOFF = RetryPolicy(max_attempts=2, backoff_base_seconds=0)


@pytest.fixture
def log_dir(tmp_path: Path) -> Iterator[Path]:
    assert_delivery_available()
    directory = tmp_path / "logs"
    with sink_installed(LocalYamlLogSink(directory)):
        yield directory


def test_the_format_version_starts_at_one() -> None:
    assert RECORD_FORMAT_VERSION == 1


async def test_every_record_and_index_line_carries_both_stamps(log_dir: Path) -> None:
    with install(fake_answer):
        _ = await call("structured", label="stamped")
        _ = await call("text", label="stamped")
    _ = await settle()

    records = read_disk(log_dir)
    assert len(records) == 2
    for record in records:
        check_contract(record)
        # First in the body, so the format is known before anything is parsed.
        assert list(record.body)[:2] == ["format_version", "llmkit_version"]
        assert record.body["format_version"] == RECORD_FORMAT_VERSION
        assert record.body["llmkit_version"] == version("omg-llmkit")
        # Last in the index line, after every key an older reader knows.
        assert list(record.index)[-2:] == ["format_version", "llmkit_version"]
        assert record.index["format_version"] == record.body["format_version"]
        assert record.index["llmkit_version"] == record.body["llmkit_version"]


async def test_a_clean_call_records_zero_repairs_and_no_header_suffix(log_dir: Path) -> None:
    with install(fake_answer):
        _ = await call("structured", label="clean")
    _ = await settle()

    (record,) = read_disk(log_dir)
    check_contract(record)
    assert record.body["repairs"] == 0
    assert record.index["repairs"] == 0
    assert "repairs=" not in record.header[1]


async def test_a_repaired_structured_answer_is_counted_on_its_ok_record(log_dir: Path) -> None:
    """One attempt, one in-call schema repair: ``ok``, but ``repairs`` says so."""

    def fake(request: TransportRequest) -> Reply:
        return Reply.json(OkSchema(ok=True)) if request.repair else Reply.text('{"ok": "maybe"}')

    with install(fake):
        _ = await llm_calls.structured_llm_call(
            "hi", OkSchema, feature=FEATURE, label="repaired", schema_repairs=1
        )
    _ = await settle()

    (record,) = read_disk(log_dir)
    check_contract(record)
    assert record.status == "ok"
    assert record.body["attempt"] == 1
    assert record.body["repairs"] == 1
    assert record.index["repairs"] == 1
    assert record.header[1].endswith(" attempt=1 repairs=1")


async def test_two_repair_rounds_count_two(log_dir: Path) -> None:
    answers = iter(['{"ok": "no"}', '{"ok": "still no"}', '{"ok": true}'])

    with install(lambda _r: Reply.text(next(answers))):
        _ = await llm_calls.structured_llm_call(
            "hi", OkSchema, feature=FEATURE, label="twice", schema_repairs=2
        )
    _ = await settle()

    (record,) = read_disk(log_dir)
    check_contract(record)
    assert record.body["repairs"] == 2
    assert record.header[1].endswith(" repairs=2")


async def test_a_tool_re_ask_is_counted_on_the_attempt_that_re_asks(log_dir: Path) -> None:
    """A tool turn re-asks on a new outer attempt: the rejected round's record
    shows the error, and the next attempt's record shows the re-ask."""

    def fake(request: TransportRequest) -> Reply:
        arguments = {"q": "a"} if request.repair else "{"
        return Reply(tool_calls=[FakeToolCall("lookup", arguments)])

    with install(fake):
        _ = await llm_calls.tool_llm_call(
            "hi", TOOLS, feature=FEATURE, label="tool-repair", retry=_NO_BACKOFF
        )
    _ = await settle()

    first, second = sorted(read_disk(log_dir), key=lambda r: cast("int", r.body["attempt"]))
    for record in (first, second):
        check_contract(record)
    assert (first.status, first.body["repairs"]) == ("ERROR", 0)
    assert (second.status, second.body["repairs"]) == ("ok", 1)
    assert second.header[1].endswith(" attempt=2 repairs=1")


def _snapshot(content: str, *, repair: bool) -> RequestSnapshot:
    return RequestSnapshot(
        messages=[{"role": "user", "content": content}], tools=[], repair=repair, settings={}
    )


@pytest.mark.parametrize(
    ("requests", "expected"),
    [
        ([], 0),
        ([_snapshot("a", repair=False)], 0),
        # A refused-temperature reissue repeats the request it replaces.
        ([_snapshot("a", repair=False), _snapshot("a", repair=False)], 0),
        ([_snapshot("a", repair=False), _snapshot("b", repair=True)], 1),
        (
            [
                _snapshot("a", repair=False),
                _snapshot("b", repair=True),
                _snapshot("b", repair=True),
            ],
            1,
        ),
        (
            [
                _snapshot("a", repair=False),
                _snapshot("b", repair=True),
                _snapshot("c", repair=True),
            ],
            2,
        ),
    ],
    ids=["none", "one-request", "reissue", "one-repair", "repair-reissued", "two-repairs"],
)
def test_repair_count_counts_rounds_not_reissues(
    requests: list[RequestSnapshot], expected: int
) -> None:
    assert _repair_count(requests) == expected


@pytest.mark.parametrize("requests", [None, "x", [1, "y"], [{"repair": "yes"}]])
def test_repair_count_tolerates_a_rewritten_history(requests: object) -> None:
    """A ``transform`` hook may rewrite ``requests``; the count never raises."""
    assert _repair_count(requests) == 0


def test_a_record_without_a_call_id_still_separates_the_repair_suffix(tmp_path: Path) -> None:
    """A directly built record may carry no correlation; line 2 stays readable."""
    record = make_record(
        requests=[_snapshot("a", repair=False), _snapshot("b", repair=True)], call_id=None
    )
    path = LocalYamlLogSink(tmp_path).write_returning_path(record)
    assert path is not None
    line_2 = path.read_text(encoding="utf-8").splitlines()[1]
    assert line_2 == f"# {record.started_at.isoformat()} | repairs=1"
