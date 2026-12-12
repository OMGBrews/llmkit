"""Tests for the correlation + timing fields on :class:`LLMCallRecord`.

Pins the July-2026 audit fixes for log-record fidelity:

* **Correlation** — every logical call mints one ``call_id`` (uuid4 hex) and
  numbers its attempts 1-based, so the N records a retried call produces
  join on ``call_id`` instead of feature + timestamp proximity (which breaks
  under concurrent same-feature fan-out). All three call surfaces
  (structured, text, stream) and the sync bridge carry them.
* **Queue wait** — ``queue_wait_ms`` records the time an attempt spent
  queued behind llmkit's own rate limiter, reset per attempt (never a stale
  carry-over), ``0.0`` when the limiter is disabled, and ``None`` when the
  attempt failed before completing an acquire. ``duration_ms`` keeps its
  meaning; provider latency ≈ ``duration_ms - queue_wait_ms``.
* **Rendering** — the three fields land in the per-call YAML and
  ``index.jsonl``, and header line 2 gains a ``call=<id[:8]> attempt=<n>``
  suffix while line 1 (the pinned ``head -1`` triage shape) is untouched.

The call-driven tests fake the provider through :mod:`llmkit.testing`, so the
queue wait they see is the real limiter slot's. One test stays on the private
``acompletion_structured`` seam; its docstring says why.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
import time
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest
import yaml

from llmkit import (
    LLMCallRecord,
    LocalYamlLogSink,
    Provider,
    RetryPolicy,
    ToolDefinition,
    capture_llm_records,
    make_provider,
)
from llmkit import (
    calls as llm_calls,
)
from llmkit.rate_limiting import GlobalRateLimiter, RateLimitPolicy, configure_rate_limit
from llmkit.rate_limiting._observability import _queue_wait_ms
from llmkit.testing import Reply, TransportRequest, install
from tests._support import OkSchema, provider_mock
from tests._support import make_record as _record

_NO_BACKOFF = RetryPolicy(max_attempts=3, backoff_base_seconds=0.0)


def _ok(_request: TransportRequest) -> Reply:
    return Reply.json(OkSchema(ok=True))


# 1. Correlation across retries.


@pytest.mark.asyncio
async def test_retried_structured_call_shares_call_id_and_numbers_attempts() -> None:
    """Three attempts of one logical call → three records joined by one
    ``call_id``, with attempts numbered 1..3."""

    def _fake(request: TransportRequest) -> Reply:
        if request.attempt is not None and request.attempt < 3:
            raise TimeoutError("transient")
        return Reply.json(OkSchema(ok=True))

    with install(_fake) as installed, capture_llm_records() as records:
        result = await llm_calls.structured_llm_call(
            "hi", OkSchema, feature="test", retry=_NO_BACKOFF
        )

    assert result.ok is True
    assert [r.attempt for r in installed.requests] == [1, 2, 3]
    assert [r.attempt for r in records] == [1, 2, 3]
    call_ids = {r.call_id for r in records}
    assert len(call_ids) == 1
    (call_id,) = call_ids
    assert call_id is not None and len(call_id) == 32


@pytest.mark.asyncio
async def test_separate_logical_calls_get_distinct_call_ids() -> None:
    """Two calls — even identical ones — never share a ``call_id``."""
    with install(_ok) as installed, capture_llm_records() as records:
        _ = await llm_calls.structured_llm_call("hi", OkSchema, feature="test")
        _ = await llm_calls.structured_llm_call("hi", OkSchema, feature="test")

    assert len(records) == 2
    assert records[0].call_id != records[1].call_id
    assert [r.attempt for r in records] == [1, 1]
    assert [r.call_id for r in installed.requests] == [r.call_id for r in records]


@pytest.mark.asyncio
async def test_text_call_records_correlation() -> None:
    """The buffered text surface carries the same correlation fields."""
    with install(lambda _request: Reply.text("hello")), capture_llm_records() as records:
        _ = await llm_calls.text_llm_call("hi", feature="test")

    assert len(records) == 1
    assert records[0].call_id is not None
    assert records[0].attempt == 1


@pytest.mark.asyncio
async def test_stream_retry_shares_call_id_across_attempts() -> None:
    """A pre-first-chunk transient failure retries under the same ``call_id``;
    each attempt is its own record (one-attempt-one-log), numbered in order."""

    def _fake(request: TransportRequest) -> Reply:
        if request.attempt == 1:
            raise TimeoutError("pre-first-chunk blip")
        return Reply.text("ok")

    with install(_fake), capture_llm_records() as records:
        chunks = [
            chunk
            async for chunk in llm_calls.text_llm_call_stream(
                "hi", feature="test", retry=RetryPolicy(max_attempts=2, backoff_base_seconds=0.0)
            )
        ]

    assert chunks == ["ok"]
    assert [r.attempt for r in records] == [1, 2]
    assert records[0].call_id == records[1].call_id is not None
    assert records[0].error is not None and "pre-first-chunk" in records[0].error
    assert records[1].error is None


def test_sync_bridge_carries_correlation() -> None:
    """``structured_llm_call_sync`` records ``call_id``/``attempt`` exactly
    like the async path — the fields cross the ``run_sync`` bridge."""
    with install(_ok), capture_llm_records() as records:
        result = llm_calls.structured_llm_call_sync("hi", OkSchema, feature="test")

    assert result.ok is True
    assert len(records) == 1
    assert records[0].call_id is not None
    assert records[0].attempt == 1


# 2. Queue wait.


@pytest.mark.asyncio
async def test_queue_wait_recorded_when_transport_acquires() -> None:
    """An attempt whose transport passed through the limiter records a
    non-``None`` ``queue_wait_ms`` (≈0 when uncontended): the real limiter slot,
    acquired around the faked round trip."""
    with install(_ok), capture_llm_records() as records:
        _ = await llm_calls.structured_llm_call("hi", OkSchema, feature="test")

    assert len(records) == 1
    assert records[0].queue_wait_ms is not None
    assert records[0].queue_wait_ms >= 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [False, True], ids=["text", "tools"])
async def test_stream_keeps_its_own_wait_across_a_queued_consumer_call(tools: bool) -> None:
    """Both calls queue on the same gate and stamp the same task's context."""
    configure_rate_limit(policy=RateLimitPolicy(max_concurrent=2))
    provider = make_provider(Provider.OPENAI, api_key="fake")
    gate = GlobalRateLimiter._get_async_gate(provider.name.casefold())
    now = 0.0

    async def release_slots() -> None:
        # Release one slot per queued call. Advance only the limiter's clock,
        # so the two waits are deterministic even on a busy runner.
        nonlocal now
        for delay in (0.125, 0.25):
            while not gate._waiters:
                await asyncio.sleep(0)
            now += delay
            gate.release()

    stream = (
        llm_calls.tool_llm_call_stream(
            "hi",
            [ToolDefinition.from_model("check", OkSchema, "Check")],
            feature="stream",
            provider=provider,
        )
        if tools
        else llm_calls.text_llm_call_stream("hi", feature="stream", provider=provider)
    )
    with (
        install(lambda _: Reply(chunks=["a", "b"])),
        capture_llm_records() as records,
        patch("llmkit.rate_limiting._tuning.now", new=lambda: now),
    ):
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            await gate.acquire()
            await gate.acquire()
            _ = group.create_task(release_slots())
            _ = await anext(stream)
            _ = await llm_calls.text_llm_call("inner", feature="inner", provider=provider)
            async for _ in stream:
                pass

    assert [(r.feature, r.queue_wait_ms) for r in records] == [("inner", 250.0), ("stream", 125.0)]


@pytest.mark.asyncio
async def test_queue_wait_is_reset_between_attempts_never_stale() -> None:
    """An attempt that fails *before* completing an acquire records ``None`` —
    never the previous attempt's stale stamp.

    Stays on the private ``acompletion_structured`` seam: it raises at the
    limiter position, before any acquire, which a :mod:`llmkit.testing` fake
    (answering inside the slot) cannot do."""
    calls = [0]

    async def _transport(*_args: object, **_kwargs: object) -> tuple[OkSchema, float | None]:
        calls[0] += 1
        if calls[0] == 1:
            async with GlobalRateLimiter.acquire_async("Google AI Studio"):
                raise TimeoutError("transient, after acquiring")
        raise RuntimeError("failed before any acquire")

    with (
        patch("llmkit._litellm.acompletion_structured", side_effect=_transport),
        patch("llmkit.providers.build_provider", return_value=provider_mock()),
        capture_llm_records() as records,
        pytest.raises(RuntimeError, match="before any acquire"),
    ):
        _ = await llm_calls.structured_llm_call("hi", OkSchema, feature="test", retry=_NO_BACKOFF)

    assert len(records) == 2
    assert records[0].queue_wait_ms is not None
    assert records[1].queue_wait_ms is None


@pytest.mark.asyncio
async def test_queue_wait_measures_contended_wait() -> None:
    """With the concurrency gate saturated, the queued caller's stamp reflects
    the real wait behind the limiter."""
    GlobalRateLimiter.configure(policy=RateLimitPolicy(max_concurrent=1), enabled=True)
    try:
        release = asyncio.Event()
        holding = asyncio.Event()

        async def _holder() -> None:
            async with GlobalRateLimiter.acquire_async("qw-test"):
                holding.set()
                _ = await release.wait()

        async def _waiter() -> float | None:
            async with GlobalRateLimiter.acquire_async("qw-test"):
                pass
            return _queue_wait_ms.get()

        holder = asyncio.create_task(_holder())
        _ = await holding.wait()
        waiter = asyncio.create_task(_waiter())
        await asyncio.sleep(0.05)
        release.set()
        wait_ms = await waiter
        await holder
        assert wait_ms is not None
        assert wait_ms >= 25.0
    finally:
        GlobalRateLimiter.configure(policy=RateLimitPolicy(max_concurrent=8), enabled=True)


# A contended call's *record* carries the wait. The holder's fake keeps the one
# slot until the test releases it; the waiter is given ``_SETTLE_SECONDS`` to
# reach the limiter before the measured ``_HOLD_SECONDS`` starts, so its real
# wait is at least the hold. Both fakes poll thread-safe events because the
# sync wrappers answer on llmkit's own loop, not the test's.
_HOLD_SECONDS = 0.1
_SETTLE_SECONDS = 0.2


class _HeldSlot:
    """A fake whose ``holder`` call keeps its limiter slot until released."""

    def __init__(self, reply: Reply) -> None:
        self._reply: Reply = reply
        self.holding: threading.Event = threading.Event()
        self.release: threading.Event = threading.Event()

    async def __call__(self, request: TransportRequest) -> Reply:
        if request.feature == "holder":
            self.holding.set()
            while not self.release.is_set():
                await asyncio.sleep(0.002)
        return self._reply


def _assert_waiter_record_carries_the_wait(records: list[LLMCallRecord]) -> None:
    by_feature = {record.feature: record for record in records}
    assert set(by_feature) == {"holder", "waiter"}
    holder, waiter = by_feature["holder"], by_feature["waiter"]
    assert waiter.queue_wait_ms is not None
    assert waiter.queue_wait_ms >= _HOLD_SECONDS * 1000.0
    assert waiter.duration_ms >= waiter.queue_wait_ms
    # The holder took the free slot at once: the wait is the waiter's alone.
    assert holder.queue_wait_ms is not None
    assert holder.queue_wait_ms < _HOLD_SECONDS * 1000.0
    assert holder.duration_ms >= (_HOLD_SECONDS + _SETTLE_SECONDS) * 1000.0


_TEXT_REPLY = Reply.text("ok")
_JSON_REPLY = Reply.json(OkSchema(ok=True))


async def _text(feature: str) -> object:
    return await llm_calls.text_llm_call("hi", feature=feature)


async def _structured(feature: str) -> object:
    return await llm_calls.structured_llm_call("hi", OkSchema, feature=feature)


def _text_sync(feature: str) -> object:
    return llm_calls.text_llm_call_sync("hi", feature=feature)


def _structured_sync(feature: str) -> object:
    return llm_calls.structured_llm_call_sync("hi", OkSchema, feature=feature)


@pytest.mark.parametrize(
    ("call", "reply"),
    [(_text, _TEXT_REPLY), (_structured, _JSON_REPLY)],
    ids=["text", "structured"],
)
async def test_contended_async_call_record_carries_its_limiter_wait(
    call: Callable[[str], Coroutine[object, object, object]], reply: Reply
) -> None:
    """With one slot, the queued call's record reports the time it queued in
    ``queue_wait_ms``, and its ``duration_ms`` includes that wait."""
    configure_rate_limit(policy=RateLimitPolicy(max_concurrent=1))
    fake = _HeldSlot(reply)
    with install(fake), capture_llm_records() as records:
        holder = asyncio.create_task(call("holder"))
        while not fake.holding.is_set():
            await asyncio.sleep(0.002)
        waiter = asyncio.create_task(call("waiter"))
        await asyncio.sleep(_SETTLE_SECONDS + _HOLD_SECONDS)
        assert not waiter.done()
        fake.release.set()
        _ = await asyncio.wait_for(asyncio.gather(holder, waiter), timeout=5.0)
    _assert_waiter_record_carries_the_wait(records)


@pytest.mark.parametrize(
    ("call", "reply"),
    [(_text_sync, _TEXT_REPLY), (_structured_sync, _JSON_REPLY)],
    ids=["text", "structured"],
)
def test_contended_sync_call_record_carries_its_limiter_wait(
    call: Callable[[str], object], reply: Reply
) -> None:
    """The same through the sync wrappers, called from two threads: both run on
    llmkit's one persistent loop, so they contend for the same slot."""
    configure_rate_limit(policy=RateLimitPolicy(max_concurrent=1))
    fake = _HeldSlot(reply)
    with install(fake), capture_llm_records() as records:
        # A new thread starts with an empty context; copy this one so the
        # capture list and the installed fake are visible to the call.
        threads = [
            threading.Thread(target=contextvars.copy_context().run, args=(call, feature))
            for feature in ("holder", "waiter")
        ]
        threads[0].start()
        assert fake.holding.wait(timeout=5.0)
        threads[1].start()
        time.sleep(_SETTLE_SECONDS + _HOLD_SECONDS)
        assert threads[1].is_alive()
        fake.release.set()
        for thread in threads:
            thread.join(timeout=5.0)
            assert not thread.is_alive()
    _assert_waiter_record_carries_the_wait(records)


@pytest.mark.asyncio
async def test_queue_wait_is_zero_when_limiter_disabled() -> None:
    """A disabled limiter stamps ``0.0`` — no queue exists, which is different
    from "never acquired" (``None``)."""
    GlobalRateLimiter.configure(policy=RateLimitPolicy(max_concurrent=8), enabled=False)
    try:
        async with GlobalRateLimiter.acquire_async("qw-test"):
            pass
        assert _queue_wait_ms.get() == 0.0
    finally:
        GlobalRateLimiter.configure(policy=RateLimitPolicy(max_concurrent=8), enabled=True)


# 3. Rendering in the sink.


def test_yaml_and_header_carry_correlation_fields(tmp_path: Path) -> None:
    """The three fields land in the YAML body, and header line 2 gains the
    ``call=<id[:8]> attempt=<n>`` suffix — line 1's pinned shape unchanged."""
    record = _record(call_id="a1b2c3d4" + "0" * 24, attempt=2, queue_wait_ms=12.34)
    path = LocalYamlLogSink(tmp_path).write_returning_path(record)
    assert path is not None
    text = path.read_text()
    comment_lines = [ln for ln in text.splitlines() if ln.startswith("# ")]
    assert len(comment_lines) == 2
    assert comment_lines[0].startswith("# ok | extraction/summary |")
    assert "call=" not in comment_lines[0]
    assert "call=a1b2c3d4 attempt=2" in comment_lines[1]
    doc = cast("dict[str, object]", yaml.safe_load(text))
    assert doc["call_id"] == "a1b2c3d4" + "0" * 24
    assert doc["attempt"] == 2
    assert doc["queue_wait_ms"] == 12.3


def test_default_record_renders_without_correlation_suffix(tmp_path: Path) -> None:
    """A directly-constructed record (all three fields ``None``) keeps the old
    two-line header verbatim and serializes explicit nulls in the body."""
    path = LocalYamlLogSink(tmp_path).write_returning_path(_record())
    assert path is not None
    text = path.read_text()
    comment_lines = [ln for ln in text.splitlines() if ln.startswith("# ")]
    assert len(comment_lines) == 2
    assert "call=" not in text.splitlines()[1]
    doc = cast("dict[str, object]", yaml.safe_load(text))
    assert "call_id" in doc and doc["call_id"] is None
    assert "attempt" in doc and doc["attempt"] is None
    assert "queue_wait_ms" in doc and doc["queue_wait_ms"] is None


def test_index_line_carries_correlation_fields(tmp_path: Path) -> None:
    """``index.jsonl`` gains the three keys, so cross-call triage can join
    retries without opening the per-call YAMLs."""
    record = _record(call_id="feedface" + "0" * 24, attempt=3, queue_wait_ms=7.77)
    assert LocalYamlLogSink(tmp_path).write_returning_path(record) is not None
    line = cast(
        "dict[str, object]",
        json.loads((tmp_path / "index.jsonl").read_text().splitlines()[0]),
    )
    assert line["call_id"] == "feedface" + "0" * 24
    assert line["attempt"] == 3
    assert line["queue_wait_ms"] == 7.8


def test_record_stays_constructible_without_new_fields() -> None:
    """The three fields are defaulted, so every existing direct constructor
    (custom sinks, test helpers) keeps working unchanged."""
    record = LLMCallRecord(
        started_at=_record().started_at,
        feature="f",
        label=None,
        model=None,
        provider=None,
        temperature=0.0,
        duration_ms=1.0,
        schema="text",
        prompt="hi",
        response=None,
        error=None,
    )
    assert record.call_id is None
    assert record.attempt is None
    assert record.queue_wait_ms is None
