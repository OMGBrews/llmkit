"""Tests for run scoping — the ``run_id`` on records, YAML bodies and index lines.

A shared log directory is only greppable by run if something writes the run
down. ``call_id`` cannot: it joins the retry attempts of one *logical call*, not
the calls of one run. These pin the field that can:

* **Resolution** — context scope, then process default, then ``LLMKIT_RUN_ID``;
  first one set wins, blank environment counts as unset, blank programmatic
  value raises. The two programmatic layers exist because they fail in opposite
  directions (a ContextVar crosses the sync bridge but not a
  :class:`threading.Thread`; a process global does the reverse), so both
  behaviours are pinned here rather than left to the docstring.
* **Propagation** — the stamp reaches every record the call layer builds.
  Each stream attempt and cache replay keeps its starting run through close.
* **Rendering** — the same ``run_id`` lands in the per-call YAML and in
  ``index.jsonl``, so index → YAML cross-referencing needs no new join key; and
  with no scope set both carry an explicit ``null``, leaving every pre-existing
  key and its order untouched.

The call-driven tests fake the provider through :mod:`llmkit.testing`.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
import yaml

from llmkit import (
    InMemoryLLMCache,
    LocalYamlLogSink,
    RetryPolicy,
    ToolDefinition,
    capture_llm_records,
    configure_llm_cache,
    configure_llm_logging,
    get_run_id,
    run_scope,
    set_run_id,
)
from llmkit import (
    calls as llm_calls,
)
from llmkit.run_scope import RUN_ID_ENV_VAR
from llmkit.testing import Reply, TransportRequest, install
from tests._support import OkSchema
from tests._support import make_record as _record

_NO_BACKOFF = RetryPolicy(max_attempts=3, backoff_base_seconds=0.0)
_TOOLS = [ToolDefinition("lookup", "Look a thing up.", {"type": "object"})]

# The index keys as of 0.8.0, before ``run_id`` existed — the shape every
# current consumer parses. Pinned so a future edit that reorders or drops one
# of them fails here rather than in someone else's audit tool.
_LEGACY_INDEX_KEYS = [
    "file",
    "timestamp",
    "feature",
    "label",
    "model",
    "provider",
    "schema",
    "call_id",
    "attempt",
    "duration_ms",
    "queue_wait_ms",
    "approximate_cost",
    "error",
]


@pytest.fixture(autouse=True)
def _reset_run_scope() -> Iterator[None]:
    """Clear the process-wide run id around every test in this module.

    ``set_run_id`` writes a module global, so without this a test that sets one
    would leak it into every later test in the session — including tests in
    other files that assert ``run_id is None``.
    """
    set_run_id(None)
    try:
        yield
    finally:
        set_run_id(None)


@pytest.fixture(autouse=True)
def _no_ambient_run_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop any real ``LLMKIT_RUN_ID`` so the suite behaves the same everywhere."""
    monkeypatch.delenv(RUN_ID_ENV_VAR, raising=False)


def _ok(_request: TransportRequest) -> Reply:
    """Answer every structured call with a valid ``OkSchema``."""
    return Reply.json(OkSchema(ok=True))


def _index_lines(log_dir: Path) -> list[dict[str, object]]:
    """Parse every ``index.jsonl`` line under *log_dir*, in write order."""
    return [
        cast("dict[str, object]", json.loads(line))
        for line in (log_dir / "index.jsonl").read_text().splitlines()
    ]


# 1. Resolution order.


def test_env_var_supplies_the_run_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """The zero-code entry point: a shell export is picked up as-is."""
    monkeypatch.setenv(RUN_ID_ENV_VAR, "from-env")
    assert get_run_id() == "from-env"


def test_env_var_is_read_fresh_not_cached_at_import(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolution reads ``os.environ`` per call, so a mid-process change lands."""
    assert get_run_id() is None
    monkeypatch.setenv(RUN_ID_ENV_VAR, "late")
    assert get_run_id() == "late"


def test_blank_env_var_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """``LLMKIT_RUN_ID=`` from a shell is "not set", not a run id — the same
    reading ``LLMKIT_LOG_DIR`` gives an empty value."""
    monkeypatch.setenv(RUN_ID_ENV_VAR, "")
    assert get_run_id() is None
    monkeypatch.setenv(RUN_ID_ENV_VAR, "   ")
    assert get_run_id() is None


def test_process_default_overrides_the_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit configuration beats the ambient environment."""
    monkeypatch.setenv(RUN_ID_ENV_VAR, "from-env")
    set_run_id("from-code")
    assert get_run_id() == "from-code"


def test_clearing_the_process_default_falls_back_to_the_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``set_run_id(None)`` clears the *programmatic* layer only."""
    monkeypatch.setenv(RUN_ID_ENV_VAR, "from-env")
    set_run_id("from-code")
    set_run_id(None)
    assert get_run_id() == "from-env"


def test_scope_overrides_the_process_default() -> None:
    """The context scope is the most specific layer, and restores on exit."""
    set_run_id("process")
    with run_scope("scoped"):
        assert get_run_id() == "scoped"
    assert get_run_id() == "process"


def test_scope_restores_the_previous_value_on_an_exception() -> None:
    """An error inside the block must not leave the scope latched on."""
    with pytest.raises(ValueError, match="boom"), run_scope("scoped"):
        raise ValueError("boom")
    assert get_run_id() is None


def test_nested_scopes_unwind_in_order() -> None:
    """Nesting is a stack, so an inner run cannot cross-tag the outer one."""
    with run_scope("outer"):
        with run_scope("inner"):
            assert get_run_id() == "inner"
        assert get_run_id() == "outer"
    assert get_run_id() is None


@pytest.mark.parametrize("blank", ["", "   ", "\n"])
def test_blank_programmatic_run_id_raises(blank: str) -> None:
    """Configuration that would silently group nothing fails loudly instead."""
    with pytest.raises(ValueError, match="non-blank"):
        set_run_id(blank)
    with pytest.raises(ValueError, match="non-blank"):
        with run_scope(blank):
            pass  # pragma: no cover - the context manager raises on entry


def test_process_default_reaches_a_worker_thread() -> None:
    """Why the process layer exists: a new thread starts with a *fresh* context,
    so a ContextVar-only design would be invisible to a thread-pool fan-out."""
    set_run_id("process")
    seen: list[str | None] = []

    def _worker() -> None:
        seen.append(get_run_id())

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join()
    assert seen == ["process"]


def test_context_scope_does_not_leak_into_a_worker_thread() -> None:
    """The documented limitation, pinned: ``run_scope`` is context-scoped, and a
    thread you start yourself does not inherit the caller's context."""
    seen: list[str | None] = []

    def _worker() -> None:
        seen.append(get_run_id())

    with run_scope("scoped"):
        thread = threading.Thread(target=_worker)
        thread.start()
        thread.join()
    assert seen == [None]


# 2. Propagation onto records.


@pytest.mark.asyncio
async def test_structured_call_stamps_the_active_run_id() -> None:
    """The structured surface carries the scope onto its record."""
    with (
        install(_ok),
        run_scope("eval-sweep"),
        capture_llm_records() as records,
    ):
        _ = await llm_calls.structured_llm_call("hi", OkSchema, feature="test")

    assert [r.run_id for r in records] == ["eval-sweep"]


@pytest.mark.asyncio
async def test_text_call_stamps_the_active_run_id() -> None:
    """So does the buffered plain-text surface, which builds its record through
    a different helper (``_build_text_record``)."""
    with (
        install(lambda _request: Reply.text("hello")),
        run_scope("eval-sweep"),
        capture_llm_records() as records,
    ):
        _ = await llm_calls.text_llm_call("hi", feature="test")

    assert [r.run_id for r in records] == ["eval-sweep"]


@pytest.mark.parametrize("tools", [False, True])
async def test_stream_resolves_the_run_before_each_transport_attempt(tools: bool) -> None:
    """Even a null id is final, and a retry takes a fresh snapshot."""

    def _flaky(request: TransportRequest) -> Reply:
        if request.attempt == 1:
            set_run_id("retry")
            raise TimeoutError("transient")
        set_run_id("during-retry")
        return Reply(chunks=["hello"])

    with install(_flaky), capture_llm_records() as records:
        stream = (
            llm_calls.tool_llm_call_stream("hi", _TOOLS, feature="test", retry=_NO_BACKOFF)
            if tools
            else llm_calls.text_llm_call_stream("hi", feature="test", retry=_NO_BACKOFF)
        )
        _ = [item async for item in stream]

    assert [(r.attempt, r.run_id) for r in records] == [(1, None), (2, "retry")]


@pytest.mark.parametrize("lane", ["text", "tool", "replay"])
@pytest.mark.parametrize("initial", [None, "original"])
async def test_stream_close_keeps_the_starting_run(lane: str, initial: str | None) -> None:
    with install(lambda _request: Reply(content="hello", chunks=["hello"])):
        if lane == "replay":
            configure_llm_cache(InMemoryLLMCache())
            _ = await llm_calls.text_llm_call("hi", feature="test")
        with capture_llm_records() as records:
            stream = (
                llm_calls.tool_llm_call_stream("hi", _TOOLS, feature="test")
                if lane == "tool"
                else llm_calls.text_llm_call_stream("hi", feature="test")
            )
            set_run_id(initial)
            _ = await anext(stream)
            with run_scope("closing"):
                await stream.aclose()

    assert [(r.cache_hit, r.run_id) for r in records] == [(lane == "replay", initial)]


@pytest.mark.parametrize("tools", [False, True])
def test_sync_stream_uses_creation_context_and_first_pull_default(
    tools: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    with install(lambda _request: Reply(chunks=["hello"])), capture_llm_records() as records:
        stream = (
            llm_calls.tool_llm_call_stream_sync("hi", _TOOLS, feature="test")
            if tools
            else llm_calls.text_llm_call_stream_sync("hi", feature="test")
        )
        with run_scope("iteration"):
            monkeypatch.setenv(RUN_ID_ENV_VAR, "first-pull")
            _ = next(stream)
            monkeypatch.setenv(RUN_ID_ENV_VAR, "last-pull")
            _ = list(stream)

    assert [r.run_id for r in records] == ["first-pull"]


def test_sequential_process_scopes_never_cross_tag() -> None:
    """Two runs in one process, tagged with their own ids and nothing else's."""
    with install(_ok), capture_llm_records() as records:
        set_run_id("run-a")
        _ = llm_calls.structured_llm_call_sync("hi", OkSchema, feature="test")
        set_run_id("run-b")
        _ = llm_calls.structured_llm_call_sync("hi", OkSchema, feature="test")
        set_run_id(None)
        _ = llm_calls.structured_llm_call_sync("hi", OkSchema, feature="test")

    assert [r.run_id for r in records] == ["run-a", "run-b", None]


def test_scope_crosses_the_sync_bridge() -> None:
    """``run_sync`` copies the calling thread's context onto the persistent
    loop, so a ContextVar-held scope reaches records built there."""
    with install(_ok), run_scope("scoped"), capture_llm_records() as records:
        _ = llm_calls.structured_llm_call_sync("hi", OkSchema, feature="test")

    assert [r.run_id for r in records] == ["scoped"]


# 3. Rendering in the sink.


def test_env_scoped_sync_call_tags_every_index_line_including_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The requester's headline case, end to end: export the variable, make a
    ``*_sync`` call that retries twice, and every line in the shared index —
    attempt 1, 2 and 3 alike — carries the run id."""
    monkeypatch.setenv(RUN_ID_ENV_VAR, "abc")
    configure_llm_logging(LocalYamlLogSink(tmp_path))

    def _flaky(request: TransportRequest) -> Reply:
        if request.attempt is not None and request.attempt < 3:
            raise TimeoutError("transient")
        return Reply.json(OkSchema(ok=True))

    with install(_flaky):
        result = llm_calls.structured_llm_call_sync(
            "hi", OkSchema, feature="test", retry=_NO_BACKOFF
        )

    assert result.ok is True
    lines = _index_lines(tmp_path)
    assert [line["attempt"] for line in lines] == [1, 2, 3]
    assert [line["run_id"] for line in lines] == ["abc", "abc", "abc"]


def test_yaml_and_index_agree_on_run_id(tmp_path: Path) -> None:
    """One call is cross-referenceable index → YAML on the existing join key,
    with the same ``run_id`` on both sides."""
    record = _record(run_id="eval-42", call_id="feedface" + "0" * 24, attempt=1)
    path = LocalYamlLogSink(tmp_path).write_returning_path(record)
    assert path is not None

    doc = cast("dict[str, object]", yaml.safe_load(path.read_text()))
    (line,) = _index_lines(tmp_path)
    assert doc["run_id"] == "eval-42"
    assert line["run_id"] == "eval-42"
    assert line["file"] == path.name
    assert doc["call_id"] == line["call_id"]


def test_unscoped_record_keeps_the_pre_run_id_shape(tmp_path: Path) -> None:
    """With no scope set, the only changes to the index line are an explicit
    ``run_id: null`` and the later ``cache_hit: false`` and
    ``first_chunk_ms: null`` — every pre-existing key
    survives, in its original order, so a current consumer parses it
    unchanged."""
    assert LocalYamlLogSink(tmp_path).write_returning_path(_record()) is not None
    (line,) = _index_lines(tmp_path)

    assert line["run_id"] is None
    assert line["cache_hit"] is False
    assert line["first_chunk_ms"] is None
    added_since_legacy = {
        "run_id",
        "cache_hit",
        "first_chunk_ms",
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
    }
    assert [key for key in line if key not in added_since_legacy] == _LEGACY_INDEX_KEYS


def test_unscoped_yaml_carries_an_explicit_null(tmp_path: Path) -> None:
    """The YAML body spells the absence out too, rather than omitting the key —
    matching how every other optional field renders."""
    path = LocalYamlLogSink(tmp_path).write_returning_path(_record())
    assert path is not None
    doc = cast("dict[str, object]", yaml.safe_load(path.read_text()))
    assert "run_id" in doc and doc["run_id"] is None


def test_run_id_does_not_touch_the_pinned_header_line(tmp_path: Path) -> None:
    """``head -1`` triage tooling greps line 1; adding a run id must not
    reshape it."""
    path = LocalYamlLogSink(tmp_path).write_returning_path(_record(run_id="eval-42"))
    assert path is not None
    first_line = path.read_text().splitlines()[0]
    assert first_line.startswith("# ok | extraction/summary |")
    assert "eval-42" not in first_line


def test_run_id_composes_with_the_log_dir_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two mechanisms are independent: redirecting the directory and
    tagging the lines can be used together, and neither disables the other."""
    monkeypatch.setenv("LLMKIT_LOG_DIR", str(tmp_path))
    monkeypatch.setenv(RUN_ID_ENV_VAR, "both-set")
    configure_llm_logging(LocalYamlLogSink())

    with install(_ok):
        _ = llm_calls.structured_llm_call_sync("hi", OkSchema, feature="test")

    (line,) = _index_lines(tmp_path)
    assert line["run_id"] == "both-set"
    assert (tmp_path / cast("str", line["file"])).is_file()
