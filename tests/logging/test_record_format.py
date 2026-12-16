"""The record format stamps and the repair count the default sink writes.

``format_version`` and ``llmkit_version`` open every YAML body and close every
``index.jsonl`` line, with identical values, so a reader knows which format it
holds before it reads anything else. ``repairs`` counts the requests in one
attempt that re-ask the model about a rejected answer, so a record whose
verdict is ``ok`` still says that its first answer was not usable: in the
YAML body, in the index line, and as a ``repairs=<n>`` suffix on header line 2.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import cast

import pytest

from llmkit import LocalYamlLogSink, RetryPolicy
from llmkit import calls as llm_calls
from llmkit.logging import INDEX_FILENAME, RECORD_FORMAT_VERSION
from llmkit.logging.local_yaml import INDEX_ERROR_MAX_CHARS, INDEX_ERROR_TRUNCATED, _repair_count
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
        # On the index line the stamps follow every key that existed before
        # them; keys added since are appended after them (``check_contract``
        # pins the whole order), so only their values are checked here.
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


# The error type, the bounded index error, index token counts, process id.


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (None, None),
        ("", None),
        ("ValueError: bad value", "ValueError"),
        ("CancelledError", "CancelledError"),
        ("openai.RateLimitError: slow down", "openai.RateLimitError"),
        ("not a type name: something", None),
    ],
)
def test_error_type_is_the_class_an_error_starts_with(
    tmp_path: Path, error: str | None, expected: str | None
) -> None:
    path = LocalYamlLogSink(tmp_path).write_returning_path(make_record(error=error))
    assert path is not None
    (record,) = read_disk(tmp_path)
    assert record.body["error_type"] == expected
    assert record.index["error_type"] == expected


def test_a_long_error_is_cut_on_the_index_line_and_whole_in_the_yaml(tmp_path: Path) -> None:
    error = "APIError: " + "traceback line\n" * 100
    assert len(error) > INDEX_ERROR_MAX_CHARS
    assert LocalYamlLogSink(tmp_path).write_returning_path(make_record(error=error)) is not None
    (record,) = read_disk(tmp_path)
    assert record.body["error"] == error
    assert record.index["error"] == error[:INDEX_ERROR_MAX_CHARS] + INDEX_ERROR_TRUNCATED
    line = (tmp_path / INDEX_FILENAME).read_text(encoding="utf-8")
    assert len(line.encode("utf-8")) < 4096


def test_a_short_error_is_whole_on_the_index_line(tmp_path: Path) -> None:
    assert LocalYamlLogSink(tmp_path).write_returning_path(make_record(error="E: x")) is not None
    (record,) = read_disk(tmp_path)
    assert record.index["error"] == "E: x"


def test_the_index_line_carries_the_usage_token_counts(tmp_path: Path) -> None:
    usage = {
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "total_tokens": 17,
        "cache_write_tokens": None,
        "cached_read_tokens": None,
    }
    sink = LocalYamlLogSink(tmp_path)
    assert sink.write_returning_path(make_record(label="counted", usage=usage)) is not None
    assert sink.write_returning_path(make_record(label="uncounted", usage=None)) is not None
    by_label = {r.body["label"]: r for r in read_disk(tmp_path)}
    counted = by_label["counted"].index
    assert (counted["prompt_tokens"], counted["completion_tokens"], counted["total_tokens"]) == (
        12,
        5,
        17,
    )
    uncounted = by_label["uncounted"].index
    assert uncounted["prompt_tokens"] is None and uncounted["total_tokens"] is None


def test_the_process_id_names_this_process_in_the_yaml_and_the_index(tmp_path: Path) -> None:
    sink = LocalYamlLogSink(tmp_path)
    assert sink.write_returning_path(make_record(label="one")) is not None
    assert sink.write_returning_path(make_record(label="two")) is not None
    records = read_disk(tmp_path)
    ids = {r.body["process_id"] for r in records} | {r.index["process_id"] for r in records}
    assert len(ids) == 1
    (only,) = ids
    assert re.fullmatch(rf"{os.getpid()}-[0-9a-f]{{8}}", cast("str", only))


@pytest.mark.skipif(sys.platform == "win32", reason="fork is POSIX-only")
def test_a_forked_child_gets_its_own_process_id() -> None:
    from llmkit.logging import local_yaml

    parent = local_yaml._process_id.get()
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        os.close(read_fd)
        _ = os.write(write_fd, local_yaml._process_id.get().encode())
        os._exit(0)
    os.close(write_fd)
    child = os.read(read_fd, 100).decode()
    os.close(read_fd)
    _ = os.waitpid(pid, 0)
    assert child.startswith(f"{pid}-")
    assert child != parent


# Literal blocks and no folding.


def test_multi_line_and_long_text_is_written_as_sent(tmp_path: Path) -> None:
    long_line = ("Answer verbatim and never invent a figure. " * 8).strip()
    prompt = f"You are a careful assistant.\n{long_line}\nThe ticket follows.\n"
    response = "line one\n  indented line\nline three"
    path = LocalYamlLogSink(tmp_path).write_returning_path(
        make_record(prompt=prompt, response=response)
    )
    assert path is not None
    raw = path.read_text(encoding="utf-8")
    # The long line survives unfolded, so grep finds a phrase from it.
    assert long_line in raw
    assert "  indented line" in raw
    assert "prompt: |" in raw
    (record,) = read_disk(tmp_path)
    assert record.body["prompt"] == prompt
    assert record.body["response"] == response


@pytest.mark.parametrize(
    "text",
    [
        "trailing space \nx",
        "tab\tthere\nx",
        "bell\x07\nx",
        "\n",
        "a\n\n\nb\n\n",
        "...\n---",
        "a\r\nb",
    ],
)
def test_text_a_literal_block_cannot_hold_still_round_trips(tmp_path: Path, text: str) -> None:
    path = LocalYamlLogSink(tmp_path).write_returning_path(make_record(response=text))
    assert path is not None
    (record,) = read_disk(tmp_path)
    assert record.body["response"] == text


@pytest.mark.parametrize("error", [ValueError("boom"), 42])
def test_a_record_whose_error_is_not_a_string_is_still_written(
    tmp_path: Path, error: object
) -> None:
    """A hand-built or transformed record may break the ``str | None`` type;
    the sink still writes it, as it did before ``error_type`` existed."""
    record = make_record()
    object.__setattr__(record, "error", error)
    outcome = LocalYamlLogSink(tmp_path).write_with_outcome(record)
    assert outcome.path is not None and outcome.path.is_file()


@pytest.mark.parametrize(
    "text", ["He said\x85 ok\nnext", "\n\n\x85  a", "a\u2028b\nc", "a\u2029\nb", "a\rb\nc"]
)
def test_text_with_other_yaml_line_breaks_round_trips(tmp_path: Path, text: str) -> None:
    path = LocalYamlLogSink(tmp_path).write_returning_path(make_record(response=text))
    assert path is not None
    (record,) = read_disk(tmp_path)
    assert record.body["response"] == text
