"""Each attempt record says what the retry layer did with it: the ``retry`` key.

A failed attempt reads ``retrying`` when the call's own retry loop tried again,
or ``final:<reason>`` when the logical call ended there; a successful attempt,
and a failed one whose deciding loop is a host's own :func:`with_retries` or
:func:`with_retries_stream`, reads null. The value is in the YAML body, on the
``index.jsonl`` line, and at the end of header line 2 when it is not null.

The unit tests pin :func:`~llmkit.retry._decide` (the one stop-or-retry rule
both loops apply), :func:`~llmkit.retry.retry_disposition` (how a record site
reaches it) and :func:`~llmkit.retry.cache_hit_disposition`. The lane tests
drive every call lane through an :mod:`llmkit.testing` fake into a fresh
:class:`~llmkit.LocalYamlLogSink`, settle delivery, and check every record with
``check_contract`` and its ``retry`` value in all three places. A mid-stream
transport failure needs the private stream seams, below the fake, which can
fail a stream only before its first chunk.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path
from typing import Literal, cast
from unittest.mock import patch

import httpx
import openai
import pytest

from llmkit import (
    NO_RETRY,
    InMemoryLLMCache,
    LLMCacheEntry,
    LocalYamlLogSink,
    PredicateAnswer,
    PredicateQuestion,
    ResultValidationError,
    RetryPolicy,
    TextDeltaEvent,
    configure_llm_cache,
    flush_llm_logs,
    get_logging_health,
)
from llmkit import calls as llm_calls
from llmkit.cache import _flight
from llmkit.providers import GoogleProvider
from llmkit.retry import (
    RetryDisposition,
    _decide,
    cache_hit_disposition,
    owned_retries,
    retry_disposition,
    with_retries,
    with_retries_stream,
)
from llmkit.testing import (
    REFUSED,
    DecisionReply,
    DecisionRequest,
    FakeToolCall,
    FakeTransport,
    Reply,
    TransportRequest,
    install,
    server_error,
    timeout_error,
)
from tests._support import OkSchema
from tests.logging._record_disk import (
    FEATURE,
    TOOLS,
    DiskRecord,
    Family,
    assert_delivery_available,
    assert_nothing_lost,
    call,
    check_contract,
    fake_answer,
    read_disk,
    settle,
    sink_installed,
)

#: The six record-writing lanes: the five chat lanes and the decision call.
type Lane = Family | Literal["decision"]
LANES: tuple[Lane, ...] = ("text", "structured", "tool", "decision", "text_stream", "tool_stream")
STREAMS: tuple[Family, ...] = ("text_stream", "tool_stream")
CHAT: tuple[Family, ...] = ("text", "structured", "tool", "text_stream", "tool_stream")

_LABEL = "disposition"
#: Two attempts, no backoff wait.
_TWO = RetryPolicy(max_attempts=2, backoff_base_seconds=0)
#: The default budgets (three attempts, one validation retry), no backoff wait.
_DEFAULT = RetryPolicy(backoff_base_seconds=0)

_DECISION_PROVIDER = GoogleProvider(api_key="placeholder")
_QUESTIONS = {"spam": PredicateQuestion("Is it spam?")}

type Expected = tuple[Literal["ok", "ERROR"], RetryDisposition | None]


# --- Helpers -------------------------------------------------------------------


@pytest.fixture
def log_dir(tmp_path: Path) -> Iterator[Path]:
    assert_delivery_available()
    directory = tmp_path / "logs"
    with sink_installed(LocalYamlLogSink(directory)):
        yield directory


def assert_retry(record: DiskRecord, expected: RetryDisposition | None) -> None:
    """*record* meets the contract and carries *expected* in all three places."""
    check_contract(record)
    assert record.body["retry"] == expected, (record.path.name, record.body["retry"])
    assert record.index["retry"] == expected, (record.path.name, record.index["retry"])
    if expected is None:
        assert " retry=" not in record.header[1], record.header[1]
    else:
        assert record.header[1].endswith(f" retry={expected}"), record.header[1]


def _of(records: list[DiskRecord], label: str) -> list[DiskRecord]:
    mine = [r for r in records if r.body["label"] == label]
    return sorted(mine, key=lambda r: cast("int", r.body["attempt"]))


def check(records: list[DiskRecord], expected: list[Expected]) -> None:
    """*records* (one call's, by attempt) have *expected*'s verdicts and values."""
    got = [(r.status, r.body["retry"]) for r in records]
    assert got == expected, [r.header for r in records]
    assert [r.body["attempt"] for r in records] == list(range(1, len(records) + 1))
    assert len({r.body["call_id"] for r in records}) == 1
    for record, (_status, retry) in zip(records, expected, strict=True):
        assert_retry(record, retry)


async def on_disk(log_dir: Path, label: str = _LABEL) -> list[DiskRecord]:
    """Settle delivery, check every record in *log_dir*, return *label*'s."""
    health = await settle()
    every = read_disk(log_dir)
    assert health.written == len(every), (health, len(every))
    for record in every:
        check_contract(record)
    return _of(every, label)


def _decision_reply(_request: DecisionRequest | None = None) -> DecisionReply:
    return DecisionReply({"spam": PredicateAnswer(probability=0.9)})


async def run(
    lane: Lane,
    *,
    label: str = _LABEL,
    retry: RetryPolicy = _DEFAULT,
    on_result: Callable[[object], Awaitable[None] | None] | None = None,
) -> object:
    """One call on *lane*; a stream is drained."""
    if lane == "decision":
        assert on_result is None, "a decision call has no on_result hook"
        return await llm_calls.decision_llm_call(
            "hi",
            _QUESTIONS,
            feature=FEATURE,
            label=label,
            provider=_DECISION_PROVIDER,
            retry=retry,
        )
    return await call(lane, label=label, retry=retry, on_result=on_result)


async def raises(call_: Awaitable[object]) -> None:
    try:
        _ = await call_
    except Exception:
        return
    raise AssertionError("the call was expected to raise")


def _answer(request: TransportRequest) -> Reply:
    """A clean answer; on the tool lanes, a tool call."""
    if request.kind.startswith("tool"):
        return Reply(content="ok", tool_calls=[FakeToolCall("lookup", {"q": "a"})])
    return fake_answer(request)


def failing(
    lane: Lane, make: Callable[[], Exception], *, first: int | None = None
) -> FakeTransport:
    """A fake for *lane* raising *make()* on the first *first* requests (all if ``None``)."""
    served = [0]

    def fails() -> bool:
        served[0] += 1
        return first is None or served[0] <= first

    if lane == "decision":

        def decide(_request: DecisionRequest) -> DecisionReply:
            if fails():
                raise make()
            return _decision_reply()

        return install(decide=decide)

    def fake(request: TransportRequest) -> Reply:
        if fails():
            raise make()
        return _answer(request)

    return install(fake)


def stalling(lane: Lane, started: asyncio.Event) -> FakeTransport:
    """A fake for *lane* that waits far longer than any test, once it has started."""

    async def stall() -> None:
        started.set()
        await asyncio.sleep(30)

    if lane == "decision":

        async def decide(_request: DecisionRequest) -> DecisionReply:
            await stall()
            return _decision_reply()

        return install(decide=decide)

    async def fake(request: TransportRequest) -> Reply:
        await stall()
        return _answer(request)

    return install(fake)


def bad_request() -> openai.BadRequestError:
    """A permanent 400: in neither retry class."""
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    return openai.BadRequestError(
        "Bad request (simulated)", response=httpx.Response(400, request=request), body=None
    )


def _reject(error: str) -> Callable[[object], None]:
    def hook(_value: object) -> None:
        raise ResultValidationError(error)

    return hook


# --- The rule: _decide ---------------------------------------------------------

#: ``ValueError`` is the validation class here, so a test controls it directly.
_RULE = RetryPolicy(
    max_attempts=3,
    validation_max_attempts=2,
    backoff_base_seconds=0,
    validation_retry_on=(ValueError,),
)


def test_decide_retries_a_transport_error_inside_the_budget() -> None:
    assert _decide(_RULE, 1, 0, server_error()) == "retrying"
    assert _decide(_RULE, 2, 0, server_error()) == "retrying"


def test_decide_stops_when_the_attempt_budget_is_spent() -> None:
    assert _decide(_RULE, 3, 0, server_error()) == "final:attempts_exhausted"
    # NO_RETRY has a budget of one attempt: a retryable error spends it.
    assert _decide(NO_RETRY, 1, 0, server_error()) == "final:attempts_exhausted"


def test_decide_counts_this_failure_against_the_validation_allowance() -> None:
    assert _decide(_RULE, 1, 0, ValueError("bad")) == "retrying"
    assert _decide(_RULE, 2, 1, ValueError("bad")) == "final:validation_exhausted"
    one = RetryPolicy(validation_max_attempts=1, validation_retry_on=(ValueError,))
    assert _decide(one, 1, 0, ValueError("bad")) == "final:validation_exhausted"


def test_decide_names_the_attempt_budget_when_both_budgets_are_spent() -> None:
    assert _decide(_RULE, 3, 1, ValueError("bad")) == "final:attempts_exhausted"
    # NO_RETRY's single attempt is spent before its validation allowance is read.
    no_retry = dataclasses.replace(NO_RETRY, validation_retry_on=(ValueError,))
    assert _decide(no_retry, 1, 0, ValueError("bad")) == "final:attempts_exhausted"


def test_decide_calls_an_ineligible_error_not_retryable() -> None:
    assert _decide(_RULE, 1, 0, RuntimeError("bug")) == "final:not_retryable"
    assert _decide(_RULE, 1, 0, bad_request()) == "final:not_retryable"


def test_decide_refuses_to_replay_a_stream_that_yielded() -> None:
    assert _decide(_RULE, 1, 0, server_error(), yielded_any=True) == "final:output_streamed"
    assert _decide(_RULE, 1, 0, ValueError("bad"), yielded_any=True) == "final:output_streamed"
    # Before the budget checks: a streamed attempt is not called exhausted.
    assert _decide(_RULE, 3, 1, server_error(), yielded_any=True) == "final:output_streamed"


def test_decide_puts_not_retryable_before_output_streamed() -> None:
    assert _decide(_RULE, 1, 0, RuntimeError("bug"), yielded_any=True) == "final:not_retryable"


def test_decide_is_pure() -> None:
    """The same exception instance is classified afresh on every call."""
    error = server_error()
    assert [_decide(_RULE, 1, 0, error) for _ in range(3)] == ["retrying"] * 3


# --- How a record site reaches it: retry_disposition ---------------------------


def test_retry_disposition_is_null_for_a_successful_attempt() -> None:
    assert retry_disposition(None, call_id="c") is None
    assert retry_disposition(None, call_id="c", yielded_any=True) is None


@pytest.mark.parametrize(
    "error",
    [asyncio.CancelledError(), KeyboardInterrupt(), GeneratorExit(), SystemExit(1)],
    ids=["CancelledError", "KeyboardInterrupt", "GeneratorExit", "SystemExit"],
)
def test_retry_disposition_calls_every_non_exception_cancelled(error: BaseException) -> None:
    """No loop catches a BaseException that is not an Exception, scope or not."""
    assert retry_disposition(error, call_id="c") == "final:cancelled"
    assert retry_disposition(error, call_id=None) == "final:cancelled"


async def test_retry_disposition_is_null_with_no_loop_running() -> None:
    assert retry_disposition(server_error(), call_id="c") is None


async def test_retry_disposition_reads_the_owning_loop_and_agrees_with_it() -> None:
    """Inside the call's own loop the record reaches the decision the loop
    then applies: the loop retried exactly where the record said it would."""
    seen: list[RetryDisposition | None] = []
    passes = [0]

    async def attempt() -> None:
        passes[0] += 1
        error = server_error()
        seen.append(retry_disposition(error, call_id="mine"))
        raise error

    with pytest.raises(openai.InternalServerError):
        await owned_retries(attempt, policy=_TWO, label="t", owner="mine")
    assert seen == ["retrying", "final:attempts_exhausted"]
    assert passes[0] == 2


async def test_retry_disposition_is_null_under_another_owner_or_a_host_loop() -> None:
    seen: list[RetryDisposition | None] = []

    async def attempt() -> None:
        error = server_error()
        seen.append(retry_disposition(error, call_id="other"))
        raise error

    with pytest.raises(openai.InternalServerError):
        await owned_retries(attempt, policy=_TWO, label="t", owner="mine")

    async def host_attempt() -> None:
        error = server_error()
        seen.append(retry_disposition(error, call_id="mine"))
        raise error

    with pytest.raises(openai.InternalServerError):
        await with_retries(host_attempt, policy=_TWO, label="host")
    assert seen == [None, None, None, None]


async def test_retry_disposition_is_null_in_a_task_the_loop_does_not_own() -> None:
    seen: list[RetryDisposition | None] = []

    async def child() -> None:
        seen.append(retry_disposition(server_error(), call_id="mine"))

    async def attempt() -> None:
        # A task copies the context, scope included, but is not the loop's task.
        await asyncio.create_task(child())

    await owned_retries(attempt, policy=_TWO, label="t", owner="mine")
    assert seen == [None]


async def test_cache_hit_disposition() -> None:
    assert cache_hit_disposition(None, rejected=False) is None
    assert cache_hit_disposition(ResultValidationError("no"), rejected=True) == "retrying"
    assert cache_hit_disposition(asyncio.CancelledError(), rejected=False) == "final:cancelled"
    assert cache_hit_disposition(GeneratorExit(), rejected=False) == "final:cancelled"
    assert cache_hit_disposition(RuntimeError("hook"), rejected=False) == "final:not_retryable"
    seen: list[RetryDisposition | None] = []

    async def attempt() -> None:
        seen.append(cache_hit_disposition(RuntimeError("hook"), rejected=False))

    # A host loop may retry what the hook raised, so llmkit does not call it final.
    await with_retries(attempt, policy=_TWO, label="host")
    assert seen == [None]


# --- The discriminator ----------------------------------------------------------


async def test_a_retried_attempt_is_not_marked_final(log_dir: Path) -> None:
    """The discriminator: it fails against an implementation that stamps every
    ``ERROR`` attempt as final.

    Attempt 1 fails with a retryable 500 and attempt 2 answers, so attempt 1
    must read ``retrying`` (not any ``final:`` value) and attempt 2 null; an
    implementation keyed on the record's error alone writes ``final:*`` on
    attempt 1 and is caught here.
    """
    with failing("text", server_error, first=1):
        assert await run("text") == "ok"
    first, second = await on_disk(log_dir)
    assert first.status == "ERROR"
    assert first.body["retry"] == "retrying"
    assert not first.header[1].endswith(" retry=final:attempts_exhausted")
    assert "retry=final" not in first.header[1]
    check([first, second], [("ERROR", "retrying"), ("ok", None)])


# --- Every lane -------------------------------------------------------------------


@pytest.mark.parametrize("lane", LANES)
async def test_retried_then_ok(lane: Lane, log_dir: Path) -> None:
    with failing(lane, server_error, first=1):
        _ = await run(lane)
    check(await on_disk(log_dir), [("ERROR", "retrying"), ("ok", None)])


@pytest.mark.parametrize("lane", LANES)
async def test_attempt_budget_exhausted(lane: Lane, log_dir: Path) -> None:
    with failing(lane, server_error):
        await raises(run(lane, retry=RetryPolicy(max_attempts=3, backoff_base_seconds=0)))
    check(
        await on_disk(log_dir),
        [("ERROR", "retrying"), ("ERROR", "retrying"), ("ERROR", "final:attempts_exhausted")],
    )


@pytest.mark.parametrize("lane", LANES)
async def test_no_retry_without_a_host_loop_spends_its_one_attempt(
    lane: Lane, log_dir: Path
) -> None:
    """``retry=NO_RETRY`` and no host loop: the call's own one-attempt loop decides."""
    with failing(lane, timeout_error):
        await raises(run(lane, retry=NO_RETRY))
    check(await on_disk(log_dir), [("ERROR", "final:attempts_exhausted")])


@pytest.mark.parametrize("lane", LANES)
async def test_a_permanent_4xx_is_not_retryable(lane: Lane, log_dir: Path) -> None:
    with failing(lane, bad_request) as installed:
        await raises(run(lane))
    requests = installed.decision_requests if lane == "decision" else installed.requests
    assert len(requests) == 1, "an ineligible error was retried"
    check(await on_disk(log_dir), [("ERROR", "final:not_retryable")])


@pytest.mark.parametrize("lane", CHAT)
async def test_a_content_filter_is_not_retryable(lane: Family, log_dir: Path) -> None:
    """On the stream lanes the filtered text was yielded first: not-retryable
    still wins over output-streamed."""
    reply = Reply.text("blocked part", finish_reason="content_filter")
    with install(lambda _r: reply) as installed:
        await raises(run(lane))
    assert len(installed.requests) == 1
    check(await on_disk(log_dir), [("ERROR", "final:not_retryable")])


async def test_a_refused_decision_is_not_retryable(log_dir: Path) -> None:
    reply = DecisionReply({"spam": REFUSED})
    with install(decide=lambda _r: reply) as installed:
        await raises(run("decision"))
    assert len(installed.decision_requests) == 1
    check(await on_disk(log_dir), [("ERROR", "final:not_retryable")])


@pytest.mark.parametrize("lane", LANES)
async def test_a_cancelled_attempt_is_final(lane: Lane, log_dir: Path) -> None:
    started = asyncio.Event()
    with stalling(lane, started):
        task = asyncio.create_task(run(lane))
        _ = await asyncio.wait_for(started.wait(), timeout=5)
        _ = task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    check(await on_disk(log_dir), [("ERROR", "final:cancelled")])


@pytest.mark.parametrize("lane", LANES)
async def test_a_cancellation_after_a_retry_ends_the_call(lane: Lane, log_dir: Path) -> None:
    """Attempt 1 is retried; attempt 2 is cancelled mid-flight and is the last."""
    started = asyncio.Event()
    served = [0]

    async def stall() -> None:
        started.set()
        await asyncio.sleep(30)

    async def fake(request: TransportRequest) -> Reply:
        served[0] += 1
        if served[0] == 1:
            raise server_error()
        await stall()
        return _answer(request)

    async def decide(_request: DecisionRequest) -> DecisionReply:
        served[0] += 1
        if served[0] == 1:
            raise server_error()
        await stall()
        return _decision_reply()

    with install(fake, decide=decide):
        task = asyncio.create_task(run(lane))
        _ = await asyncio.wait_for(started.wait(), timeout=5)
        _ = task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    check(await on_disk(log_dir), [("ERROR", "retrying"), ("ERROR", "final:cancelled")])


# --- Validation allowance -------------------------------------------------------


async def test_text_on_result_rejections_spend_the_validation_allowance(log_dir: Path) -> None:
    with install(fake_answer) as installed:
        await raises(run("text", on_result=_reject("not good enough")))
    assert len(installed.requests) == 2
    check(await on_disk(log_dir), [("ERROR", "retrying"), ("ERROR", "final:validation_exhausted")])


async def test_structured_on_result_rejections_spend_the_validation_allowance(
    log_dir: Path,
) -> None:
    with install(fake_answer):
        await raises(run("structured", on_result=_reject("not good enough")))
    check(await on_disk(log_dir), [("ERROR", "retrying"), ("ERROR", "final:validation_exhausted")])


async def test_structured_unparseable_answers_spend_the_validation_allowance(
    log_dir: Path,
) -> None:
    with install(lambda _r: Reply.text("not json")):
        await raises(run("structured"))
    check(await on_disk(log_dir), [("ERROR", "retrying"), ("ERROR", "final:validation_exhausted")])


@pytest.mark.parametrize("lane", ["tool", "tool_stream"])
async def test_malformed_tool_arguments_spend_the_validation_allowance(
    lane: Family, log_dir: Path
) -> None:
    with install(lambda _r: Reply(tool_calls=[FakeToolCall("lookup", "{")])) as installed:
        await raises(run(lane))
    assert len(installed.requests) == 2
    check(await on_disk(log_dir), [("ERROR", "retrying"), ("ERROR", "final:validation_exhausted")])


async def test_a_validation_retry_then_a_spent_attempt_budget(log_dir: Path) -> None:
    """Both budgets spent on attempt 2: the attempt budget is named."""
    with install(fake_answer):
        await raises(run("text", retry=_TWO, on_result=_reject("no")))
    check(await on_disk(log_dir), [("ERROR", "retrying"), ("ERROR", "final:attempts_exhausted")])


# --- Streams --------------------------------------------------------------------


@pytest.mark.parametrize("lane", STREAMS)
async def test_a_retryable_failure_after_streamed_output_is_final(
    lane: Family, log_dir: Path
) -> None:
    """A transport error after chunks reached the consumer is not replayed,
    though it is retryable and the budget has room."""

    def seam(*_args: object, **_kwargs: object) -> AsyncIterator[str]:
        async def gen() -> AsyncIterator[str]:
            yield "par"
            yield "tial"
            raise timeout_error()

        return gen()

    target = "astream_text" if lane == "text_stream" else "astream_tools"
    with patch(f"llmkit._litellm.{target}", side_effect=seam) as stream:
        await raises(run(lane))
    assert stream.call_count == 1
    check(await on_disk(log_dir), [("ERROR", "final:output_streamed")])


async def test_a_tool_round_that_streamed_prose_before_bad_arguments_is_final(
    log_dir: Path,
) -> None:
    """The audit's case: prose was yielded, then every tool call was malformed.
    A validation failure the allowance would retry, refused because output streamed."""
    reply = Reply(chunks=["let me ", "look"], tool_calls=[FakeToolCall("lookup", "{")])
    with install(lambda _r: reply) as installed:
        await raises(run("tool_stream", retry=RetryPolicy(max_attempts=3, backoff_base_seconds=0)))
    assert len(installed.requests) == 1
    check(await on_disk(log_dir), [("ERROR", "final:output_streamed")])


@pytest.mark.parametrize("lane", STREAMS)
async def test_an_abandoned_stream_is_cancelled(lane: Family, log_dir: Path) -> None:
    async def nothing() -> None:
        return None

    with install(lambda _r: Reply(chunks=["a ", "b ", "c"])):
        _ = await call(lane, label=_LABEL, retry=_DEFAULT, after_first=nothing)
    check(await on_disk(log_dir), [("ERROR", "final:cancelled")])


async def test_a_tool_stream_closed_after_its_result_is_ok(log_dir: Path) -> None:
    """The round completed before the consumer closed it: ``error`` and
    ``retry`` are both null although ``GeneratorExit`` was in flight."""
    with install(_answer):
        stream = llm_calls.tool_llm_call_stream("hi", TOOLS, feature=FEATURE, label=_LABEL)
        async for item in stream:
            if not isinstance(item, TextDeltaEvent):
                break
        await stream.aclose()
    check(await on_disk(log_dir), [("ok", None)])


# --- Response cache -------------------------------------------------------------


@pytest.mark.parametrize("lane", ["text", "structured"])
async def test_a_rejected_hit_is_retrying_and_the_live_attempt_has_its_own(
    lane: Family, log_dir: Path
) -> None:
    configure_llm_cache(InMemoryLLMCache())
    seen: list[object] = []

    def reject_the_stored_answer(value: object) -> None:
        seen.append(value)
        if len(seen) == 1:
            raise ResultValidationError("stored answer rejected")

    with install(fake_answer):
        _ = await run(lane, label="seed")
        _ = await run(lane, on_result=reject_the_stored_answer)
    records = await on_disk(log_dir)
    check(records, [("ERROR", "retrying"), ("ok", None)])
    assert [r.body["cache_hit"] for r in records] == [True, False]


@pytest.mark.parametrize("lane", ["text", "structured"])
async def test_a_rejected_hit_then_a_failed_live_attempt(lane: Family, log_dir: Path) -> None:
    """The hit spends none of the loop's budget: the live attempt is the
    loop's first, and under ``NO_RETRY`` its last."""
    configure_llm_cache(InMemoryLLMCache())
    served = [0]

    def fake(request: TransportRequest) -> Reply:
        served[0] += 1
        if served[0] > 1:
            raise server_error()
        return fake_answer(request)

    with install(fake):
        _ = await run(lane, label="seed")
        await raises(run(lane, retry=NO_RETRY, on_result=_reject("stale")))
    records = await on_disk(log_dir)
    check(records, [("ERROR", "retrying"), ("ERROR", "final:attempts_exhausted")])
    assert [r.body["cache_hit"] for r in records] == [True, False]


async def test_a_hit_whose_hook_raises_outside_the_budget_is_final(log_dir: Path) -> None:
    configure_llm_cache(InMemoryLLMCache())

    def broken(_value: object) -> None:
        raise RuntimeError("hook bug")

    with install(fake_answer) as installed:
        _ = await run("text", label="seed")
        with pytest.raises(RuntimeError, match="hook bug"):
            _ = await run("text", on_result=broken)
    assert len(installed.requests) == 1
    records = await on_disk(log_dir)
    check(records, [("ERROR", "final:not_retryable")])
    assert records[0].body["cache_hit"] is True


async def test_an_accepted_stream_hit_is_null_and_an_abandoned_one_cancelled(
    log_dir: Path,
) -> None:
    configure_llm_cache(InMemoryLLMCache())

    async def nothing() -> None:
        return None

    with install(lambda _r: Reply(chunks=["a ", "b"])) as installed:
        _ = await call("text_stream", label="seed")
        _ = await call("text_stream", label="accepted")
        _ = await call("text_stream", label=_LABEL, after_first=nothing)
    assert len(installed.requests) == 1
    accepted = await on_disk(log_dir, "accepted")
    check(accepted, [("ok", None)])
    abandoned = await on_disk(log_dir)
    check(abandoned, [("ERROR", "final:cancelled")])
    assert [r.body["cache_hit"] for r in accepted + abandoned] == [True, True]


def _watching_followers(
    following: asyncio.Event,
) -> Callable[[str], tuple[bool, asyncio.Future[LLMCacheEntry | None]]]:
    def watch(key: str) -> tuple[bool, asyncio.Future[LLMCacheEntry | None]]:
        leader, flight = _flight.lead_or_follow(key)
        if not leader:
            following.set()
        return leader, flight

    return watch


@pytest.mark.parametrize("accept_the_leaders", [True, False], ids=["accepts", "rejects"])
async def test_each_hit_offered_after_a_rejection_has_its_own_disposition(
    accept_the_leaders: bool, log_dir: Path
) -> None:
    """Criterion 3's second hit: the follower rejects the stored entry, then is
    offered the single-flight leader's entry. Accepted, that hit ends the call
    (null, no live attempt); rejected, it is ``retrying`` and the live attempt
    that follows has its own value."""
    configure_llm_cache(InMemoryLLMCache())
    following = asyncio.Event()
    release = asyncio.Event()
    served = [0]

    async def fake(_request: TransportRequest) -> Reply:
        served[0] += 1
        if served[0] == 1:
            return Reply.text("stored")
        if served[0] == 2:
            _ = await release.wait()
            return Reply.text("leader's")
        return Reply.text("own")

    def leader_hook(text: object) -> None:
        if text == "stored":
            raise ResultValidationError("leader wants fresh")

    def follower_hook(text: object) -> None:
        if text == "stored" or (text == "leader's" and not accept_the_leaders):
            raise ResultValidationError(f"follower rejects {text}")

    with pytest.MonkeyPatch.context() as mp, install(fake):
        mp.setattr("llmkit.cache.read_through.lead_or_follow", _watching_followers(following))
        _ = await run("text", label="seed")
        leader = asyncio.create_task(run("text", label="leader", on_result=leader_hook))
        follower = asyncio.create_task(run("text", label=_LABEL, on_result=follower_hook))
        _ = await asyncio.wait_for(following.wait(), timeout=5)
        release.set()
        results = await asyncio.gather(leader, follower)

    assert results == ["leader's", "leader's" if accept_the_leaders else "own"]
    check(await on_disk(log_dir, "leader"), [("ERROR", "retrying"), ("ok", None)])
    mine = await on_disk(log_dir)
    if accept_the_leaders:
        check(mine, [("ERROR", "retrying"), ("ok", None)])
        assert [r.body["cache_hit"] for r in mine] == [True, True]
    else:
        check(mine, [("ERROR", "retrying"), ("ERROR", "retrying"), ("ok", None)])
        assert [r.body["cache_hit"] for r in mine] == [True, True, False]


async def test_a_follower_cancelled_after_a_rejected_hit_writes_nothing_more(
    log_dir: Path,
) -> None:
    """A cancellation while the follower waits on the leader ends the call
    after its rejected hit: that hit read ``retrying`` (decided before the
    wait) and no later record exists, the documented cut-off shape."""
    configure_llm_cache(InMemoryLLMCache())
    following = asyncio.Event()
    release = asyncio.Event()
    served = [0]

    async def fake(_request: TransportRequest) -> Reply:
        served[0] += 1
        if served[0] == 2:
            _ = await release.wait()
        return Reply.text("stored" if served[0] == 1 else "fresh")

    def only_fresh(text: object) -> None:
        if text == "stored":
            raise ResultValidationError("stale")

    with pytest.MonkeyPatch.context() as mp, install(fake):
        mp.setattr("llmkit.cache.read_through.lead_or_follow", _watching_followers(following))
        _ = await run("text", label="seed")
        leader = asyncio.create_task(run("text", label="leader", on_result=only_fresh))
        follower = asyncio.create_task(run("text", label=_LABEL, on_result=only_fresh))
        _ = await asyncio.wait_for(following.wait(), timeout=5)
        _ = follower.cancel()
        with pytest.raises(asyncio.CancelledError):
            await follower
        release.set()
        assert await leader == "fresh"
    check(await on_disk(log_dir), [("ERROR", "retrying")])


# --- Host loops -----------------------------------------------------------------


@pytest.mark.parametrize("lane", ["text", "structured", "tool", "decision"])
async def test_a_host_loop_around_no_retry_leaves_retry_null(lane: Lane, log_dir: Path) -> None:
    with failing(lane, server_error, first=1):
        _ = await with_retries(lambda: run(lane, retry=NO_RETRY), policy=_TWO, label="host")
    check(await on_disk(log_dir), [("ERROR", None), ("ok", None)])


async def test_a_host_loop_that_gives_up_leaves_retry_null(log_dir: Path) -> None:
    """The host's loop decided: llmkit claims neither a retry nor a final stop."""
    with failing("text", server_error), pytest.raises(openai.InternalServerError):
        _ = await with_retries(lambda: run("text", retry=NO_RETRY), policy=_TWO, label="host")
    check(await on_disk(log_dir), [("ERROR", None), ("ERROR", None)])


async def test_an_accidental_double_wrap_leaves_retry_null(log_dir: Path) -> None:
    with (
        failing("text", server_error, first=1),
        pytest.warns(RuntimeWarning, match="retry=NO_RETRY"),
    ):
        _ = await with_retries(lambda: run("text", retry=_DEFAULT), policy=_TWO, label="host")
    check(await on_disk(log_dir), [("ERROR", None), ("ok", None)])


@pytest.mark.parametrize("lane", STREAMS)
async def test_a_host_stream_loop_leaves_retry_null(lane: Family, log_dir: Path) -> None:
    def attempt(_n: int) -> AsyncGenerator[object]:
        if lane == "text_stream":
            return llm_calls.text_llm_call_stream(
                "hi", feature=FEATURE, label=_LABEL, retry=NO_RETRY
            )
        return llm_calls.tool_llm_call_stream(
            "hi", TOOLS, feature=FEATURE, label=_LABEL, retry=NO_RETRY
        )

    with failing(lane, timeout_error, first=1):
        stream = with_retries_stream(
            attempt,
            policy=_TWO,
            label="host",
            surface="host",
        )
        _ = [item async for item in stream]
    check(await on_disk(log_dir), [("ERROR", None), ("ok", None)])


async def test_a_call_inside_a_host_except_block_records_null(log_dir: Path) -> None:
    """The host's handled exception is in ``sys.exception()`` while the call
    runs; neither successful record may take a disposition from it."""
    with install(_answer):
        try:
            raise RuntimeError("the host's own error")
        except RuntimeError:
            _ = await run("text")
            stream = llm_calls.tool_llm_call_stream("hi", TOOLS, feature=FEATURE, label="tools")
            async for item in stream:
                if not isinstance(item, TextDeltaEvent):
                    break
            await stream.aclose()
    check(await on_disk(log_dir), [("ok", None)])
    check(await on_disk(log_dir, "tools"), [("ok", None)])


# --- Sync forms -----------------------------------------------------------------


def _settle_sync() -> None:
    assert flush_llm_logs(timeout=5.0), "log delivery did not settle"
    assert_nothing_lost(get_logging_health())


def _disk_sync(log_dir: Path, label: str = _LABEL) -> list[DiskRecord]:
    _settle_sync()
    every = read_disk(log_dir)
    for record in every:
        check_contract(record)
    return _of(every, label)


def test_sync_forms_record_the_same_dispositions(log_dir: Path) -> None:
    with failing("text", server_error, first=1):
        assert llm_calls.text_llm_call_sync("hi", feature=FEATURE, label="text", retry=_TWO) == "ok"
    # The structured lane raises instructor's wrapper of the 500.
    with failing("structured", server_error), pytest.raises(Exception, match="Internal server"):
        _ = llm_calls.structured_llm_call_sync(
            "hi", OkSchema, feature=FEATURE, label="structured", retry=_TWO
        )
    with failing("decision", bad_request), pytest.raises(openai.BadRequestError):
        _ = llm_calls.decision_llm_call_sync(
            "hi", _QUESTIONS, feature=FEATURE, label="decision", provider=_DECISION_PROVIDER
        )
    check(_disk_sync(log_dir, "text"), [("ERROR", "retrying"), ("ok", None)])
    check(
        _disk_sync(log_dir, "structured"),
        [("ERROR", "retrying"), ("ERROR", "final:attempts_exhausted")],
    )
    check(_disk_sync(log_dir, "decision"), [("ERROR", "final:not_retryable")])


# --- One folder, every lane -----------------------------------------------------


async def test_one_folder_of_every_lane_and_value(log_dir: Path) -> None:
    """Every lane and every value in one folder, each line agreeing with its YAML.

    The folder this writes is the one the audit's index-agreement script is
    run over.
    """
    for lane in LANES:
        with failing(lane, server_error, first=1):
            _ = await run(lane, label=f"ok-{lane}")
        with failing(lane, server_error):
            await raises(run(lane, label=f"spent-{lane}", retry=_TWO))
    with install(fake_answer):
        await raises(run("text", label="validation", on_result=_reject("no")))
        await raises(run("structured", label="ineligible", on_result=_raise_runtime))
    reply = Reply(chunks=["let me ", "look"], tool_calls=[FakeToolCall("lookup", "{")])
    with install(lambda _r: reply):
        await raises(run("tool_stream", label="streamed"))

    async def nothing() -> None:
        return None

    with install(lambda _r: Reply(chunks=["a ", "b"])):
        _ = await call("text_stream", label="abandoned", after_first=nothing)

    health = await settle()
    every = read_disk(log_dir)
    assert health.written == len(every)
    values = set[object]()
    for record in every:
        check_contract(record)
        assert record.index["retry"] == record.body["retry"]
        values.add(record.body["retry"])
    assert values == {
        None,
        "retrying",
        "final:attempts_exhausted",
        "final:validation_exhausted",
        "final:not_retryable",
        "final:output_streamed",
        "final:cancelled",
    }
    assert {r.body["schema"] for r in every} >= {
        "text",
        "OkSchema",
        "tools",
        "decision",
        "stream",
        "tools-stream",
    }


def _raise_runtime(_value: object) -> None:
    raise RuntimeError("hook bug")
