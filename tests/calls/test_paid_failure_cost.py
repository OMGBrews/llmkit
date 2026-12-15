"""What a paid attempt that did not produce an answer cost.

A completion the provider truncated, filtered or marked failed was still
answered and billed, so its error and its log record carry the cost the
provider or LiteLLM reported. A structured attempt's in-call schema-repair
sends are each paid for, so its cost, usage and TPM debit are totals over every
send that returned, while a truncation's own counts describe the truncated
send alone. The per-send costs below are distinct, so an implementation that
keeps only the last send's cost fails.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, AbstractContextManager, asynccontextmanager
from unittest.mock import MagicMock, patch

import litellm
import pytest
from instructor.core import InstructorRetryException
from pydantic import BaseModel

from llmkit import (
    NO_RETRY,
    ContentFilterError,
    FinishReasonError,
    OutputLimitDiagnostics,
    OutputLimitError,
    Provider,
    ProviderFailureError,
    StructuredOutputError,
    TokenUsage,
    ToolDefinition,
    capture_llm_records,
    make_provider,
    structured_llm_call,
    text_llm_call,
    tool_llm_call,
)
from llmkit.testing import Reply, install


class _Number(BaseModel):
    n: int


_PROVIDER = make_provider(Provider.OPENAI, api_key="fake")
_TOOLS = [ToolDefinition(name="lookup", description="Look up", parameters={"type": "object"})]

# The first send's answer fails the schema and is re-asked; every later send
# reports its own counts and cost.
_FIRST = Reply.text("not json", usage=TokenUsage(10, 5, 15), cost=0.001)
_TOTAL_COST = 0.005  # 0.001 + 0.004: a last-send-only cost reads 0.004.


@asynccontextmanager
async def _debits_into(debits: list[int | None]) -> AsyncGenerator[MagicMock]:
    slot = MagicMock()
    slot.record_tokens = debits.append
    yield slot


def _limiter(debits: list[int | None]) -> AbstractContextManager[object]:
    def acquire(_name: str) -> AbstractAsyncContextManager[MagicMock]:
        return _debits_into(debits)

    return patch("llmkit._litellm.GlobalRateLimiter.acquire_async", acquire)


def _usage(prompt: int, completion: int, total: int) -> dict[str, int | None]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "cache_write_tokens": None,
        "cached_read_tokens": None,
    }


# --- The buffered lanes' errors carry the cost --------------------------------


@pytest.mark.parametrize(
    ("finish_reason", "native", "error_type"),
    [
        ("length", None, OutputLimitError),
        ("content_filter", None, ContentFilterError),
        ("stop", "MALFORMED_RESPONSE", ProviderFailureError),
    ],
)
@pytest.mark.parametrize("lane", ["text", "tool"])
async def test_a_paid_failed_completion_carries_its_cost(
    lane: str, finish_reason: str, native: str | None, error_type: type[Exception]
) -> None:
    """The error a caller catches exposes what the attempt cost."""
    reply = Reply.text(
        "part",
        finish_reason=finish_reason,
        native_finish_reason=native,
        usage=TokenUsage(3, 2, 5),
        cost=0.002,
    )
    with install(lambda _r: reply), pytest.raises(error_type) as caught:
        if lane == "text":
            _ = await text_llm_call("q", feature="f", retry=NO_RETRY, provider=_PROVIDER)
        else:
            _ = await tool_llm_call("q", _TOOLS, feature="f", retry=NO_RETRY, provider=_PROVIDER)
    error = caught.value
    assert isinstance(error, OutputLimitError | FinishReasonError)
    assert error.approximate_cost == 0.002


# --- A structured attempt's cost is the sum of its sends ----------------------


async def test_a_repaired_answer_records_the_cost_of_every_send() -> None:
    replies = iter([_FIRST, Reply.text('{"n": 1}', usage=TokenUsage(20, 3, 23), cost=0.004)])
    with install(lambda _r: next(replies)), capture_llm_records() as records:
        result = await structured_llm_call(
            "q", _Number, feature="f", retry=NO_RETRY, provider=_PROVIDER
        )
    assert result.n == 1
    [record] = records
    assert record.error is None
    assert record.usage == _usage(30, 8, 38)
    assert record.approximate_cost == pytest.approx(_TOTAL_COST)


async def test_an_exhausted_repair_records_the_cost_of_every_send() -> None:
    replies = iter([_FIRST, Reply.text("still not", usage=TokenUsage(20, 3, 23), cost=0.004)])
    with (
        install(lambda _r: next(replies)),
        capture_llm_records() as records,
        pytest.raises(StructuredOutputError) as caught,
    ):
        _ = await structured_llm_call("q", _Number, feature="f", retry=NO_RETRY, provider=_PROVIDER)
    assert caught.value.approximate_cost == pytest.approx(_TOTAL_COST)
    [record] = records
    assert record.usage == _usage(30, 8, 38)
    assert record.approximate_cost == pytest.approx(_TOTAL_COST)


async def test_a_repair_that_fails_on_transport_records_the_sends_that_were_paid() -> None:
    """Two paid sends and then a transport failure: the failed send was not
    paid for and adds nothing; the two before it are summed."""
    sends: list[int] = []

    def answer(_request: object) -> Reply:
        sends.append(len(sends))
        if len(sends) == 1:
            return _FIRST
        if len(sends) == 2:
            return Reply.text("still not", usage=TokenUsage(20, 3, 23), cost=0.004)
        raise litellm.exceptions.APIConnectionError(
            message="boom", llm_provider="openai", model="gpt-4.1-mini"
        )

    with (
        install(answer),
        capture_llm_records() as records,
        pytest.raises(InstructorRetryException),
    ):
        _ = await structured_llm_call(
            "q", _Number, feature="f", retry=NO_RETRY, provider=_PROVIDER, schema_repairs=2
        )
    assert len(sends) == 3
    [record] = records
    assert record.error is not None and record.error.startswith("APIConnectionError")
    assert record.usage == _usage(30, 8, 38)
    assert record.approximate_cost == pytest.approx(_TOTAL_COST)


@pytest.mark.parametrize(
    ("finish_reason", "native", "error_type"),
    [
        ("content_filter", None, ContentFilterError),
        ("stop", "MALFORMED_RESPONSE", ProviderFailureError),
    ],
)
async def test_a_repair_that_ends_filtered_or_failed_records_and_debits_the_total(
    finish_reason: str, native: str | None, error_type: type[FinishReasonError]
) -> None:
    """Both sends were paid for: the error, the record and the TPM debit all
    carry the in-call total, as an exhausted repair already does."""
    ending = Reply.text(
        "blocked",
        finish_reason=finish_reason,
        native_finish_reason=native,
        usage=TokenUsage(20, 3, 23),
        cost=0.004,
    )
    replies = iter([_FIRST, ending])
    debits: list[int | None] = []
    with (
        _limiter(debits),
        install(lambda _r: next(replies)),
        capture_llm_records() as records,
        pytest.raises(error_type) as caught,
    ):
        _ = await structured_llm_call("q", _Number, feature="f", retry=NO_RETRY, provider=_PROVIDER)
    assert caught.value.usage.counts() == (30, 8, 38)
    assert caught.value.approximate_cost == pytest.approx(_TOTAL_COST)
    assert debits == [38]
    [record] = records
    assert record.usage == _usage(30, 8, 38)
    assert record.approximate_cost == pytest.approx(_TOTAL_COST)


# --- A truncation describes the truncated send --------------------------------


async def test_a_repair_that_ends_truncated_describes_the_truncated_send() -> None:
    """With ``max_tokens=5`` and 10 completion tokens over two sends, the
    truncation's own counts are the last send's (5), never the in-call total,
    which no single completion under the cap could have generated. The
    attempt's usage and cost stay the in-call totals, and the total is
    debited."""
    truncated = Reply.text(
        '{"n": ', finish_reason="length", usage=TokenUsage(30, 5, 35), cost=0.004
    )
    replies = iter([_FIRST, truncated])
    debits: list[int | None] = []
    with (
        _limiter(debits),
        install(lambda _r: next(replies)),
        capture_llm_records() as records,
        pytest.raises(OutputLimitError) as caught,
    ):
        _ = await structured_llm_call(
            "q", _Number, feature="f", retry=NO_RETRY, provider=_PROVIDER, max_tokens=5
        )
    error = caught.value
    assert error.completion_tokens == 5
    assert "generated 5 tokens" in str(error)
    assert error.diagnostics == OutputLimitDiagnostics(
        partial_text='{"n": ',
        finish_reason="length",
        prompt_tokens=30,
        completion_tokens=5,
        total_tokens=35,
        reasoning_tokens=None,
    )
    assert error.usage is not None
    assert error.usage.counts() == (40, 10, 50)
    assert error.approximate_cost == pytest.approx(_TOTAL_COST)
    assert debits == [50]
    [record] = records
    assert record.output_limit == {
        "finish_reason": "length",
        "prompt_tokens": 30,
        "completion_tokens": 5,
        "total_tokens": 35,
        "reasoning_tokens": None,
    }
    assert record.usage == _usage(40, 10, 50)
    assert record.approximate_cost == pytest.approx(_TOTAL_COST)


async def test_a_truncated_structured_attempt_is_debited() -> None:
    """A truncation was paid for, so the TPM limiter is debited for it, as
    every other ending of the attempt is."""
    truncated = Reply.text('{"n": ', finish_reason="length", usage=TokenUsage(7, 64, 71))
    debits: list[int | None] = []
    with (
        _limiter(debits),
        install(lambda _r: truncated),
        pytest.raises(OutputLimitError),
    ):
        _ = await structured_llm_call(
            "q", _Number, feature="f", retry=NO_RETRY, provider=_PROVIDER, max_tokens=64
        )
    assert debits == [71]


# --- The message --------------------------------------------------------------


def test_an_unreported_completion_count_reads_as_unknown() -> None:
    error = OutputLimitError(model="m", max_tokens=5, completion_tokens=None)
    assert "None" not in str(error)
    assert "generated token count not reported" in str(error)
    assert error.approximate_cost is None


def test_a_reported_completion_count_is_in_the_message() -> None:
    error = OutputLimitError(model="m", max_tokens=5, completion_tokens=4, approximate_cost=0.01)
    assert "(max_tokens=5, generated 4 tokens)" in str(error)
    assert error.approximate_cost == 0.01


# --- A last send that reported a cost but no counts -----------------------------


@pytest.mark.parametrize("ending", ["truncated", "exhausted", "transport", "success"])
async def test_a_last_send_without_counts_keeps_the_earlier_sends_usage(ending: str) -> None:
    """instructor rewrites ``usage`` to its in-call total only on a completion
    that reported counts. When the last send reported none, the attempt's
    usage and TPM debit still cover the earlier send, and its cost still
    covers both."""
    last = {
        "truncated": Reply.text('{"n": ', finish_reason="length", cost=0.004),
        "exhausted": Reply.text("still not", cost=0.004),
        "transport": Reply.text("still not", cost=0.004),
        "success": Reply.text('{"n": 1}', cost=0.004),
    }[ending]
    sends: list[int] = []

    def answer(_request: object) -> Reply:
        sends.append(len(sends))
        if len(sends) == 1:
            return _FIRST
        if len(sends) == 2:
            return last
        raise litellm.exceptions.APIConnectionError(
            message="boom", llm_provider="openai", model="gpt-4.1-mini"
        )

    expected_error: type[BaseException] | None = {
        "truncated": OutputLimitError,
        "exhausted": StructuredOutputError,
        "transport": InstructorRetryException,
        "success": None,
    }[ending]
    debits: list[int | None] = []
    with _limiter(debits), install(answer), capture_llm_records() as records:
        call = structured_llm_call(
            "q",
            _Number,
            feature="f",
            retry=NO_RETRY,
            provider=_PROVIDER,
            schema_repairs=2 if ending == "transport" else 1,
        )
        if expected_error is None:
            _ = await call
        else:
            with pytest.raises(expected_error):
                _ = await call
    assert debits == [15]
    [record] = records
    assert record.usage == _usage(10, 5, 15)
    assert record.approximate_cost == pytest.approx(_TOTAL_COST)
