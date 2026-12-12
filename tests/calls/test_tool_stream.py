"""Offline contract tests for the streaming tool-call primitive.

The invariants that separate this lane from the two it borrows from:

* it yields a **union** — text events, then exactly one terminal
  ``ToolCallResult`` — where the text stream yields ``str`` and the buffered
  tool lane yields nothing at all;
* argument fragments spread across chunks reassemble by their cumulative index;
* the salvage contract (`invalid_calls`) is the buffered lane's, because both
  lanes now go through one parser;
* a consumer that takes the result and stops has **completed** the call, while
  one that leaves earlier has abandoned it, and the log record tells them apart.

The call-level tests fake the provider through :mod:`llmkit.testing`. The
transport-level tests drive the real ``astream_tools`` over a faked LiteLLM
stream, and the cancellation test parks the private ``astream_tools`` seam
mid-stream, which the public fake cannot do (it fails or waits only before the
first chunk).

Mutation check (recorded per the resolved-sibling convention): with the
``if completed_at is None:`` guard removed from ``_stream_tools_once``'s abandonment
arm, ``test_taking_the_result_and_stopping_is_a_completed_call_not_an_abandonment``
fails — the idiomatic consumer's record carries ``STREAM_ABANDONED_ERROR``
beside populated ``tool_calls``; restored, it passes.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import cast, final
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from llmkit import (
    NO_RETRY,
    Provider,
    RetryPolicy,
    TextDeltaEvent,
    ToolArgumentError,
    ToolCallResult,
    ToolChoiceUnsupportedError,
    ToolDefinition,
    ToolName,
    capture_llm_records,
    flush_llm_logs_async,
    make_provider,
    tool_llm_call_stream,
    tool_llm_call_stream_sync,
)
from llmkit._litellm import StreamedToolTurn
from llmkit._transport import WireUsage
from llmkit.calls import STREAM_ABANDONED_ERROR
from llmkit.testing import FakeToolCall, Reply, TransportRequest, install, timeout_error
from llmkit.tools import TokenUsage, ToolChoice
from tests._support import capturing_sink, provider_mock, quiet_logging


class _AdditionArgs(BaseModel):
    left: int
    right: int


def _add_tool() -> ToolDefinition:
    return ToolDefinition.from_model("add", _AdditionArgs, "Add two integer values.")


def _add_call(arguments: str = '{"left": 1, "right": 1}', id: str = "call_1") -> FakeToolCall:
    return FakeToolCall("add", arguments, id=id)


_USAGE = TokenUsage(prompt_tokens=3, completion_tokens=4, total_tokens=7)


async def test_yields_text_events_then_the_completed_result() -> None:
    """The shape committed to the consumer: deltas, then one terminal result."""
    reply = Reply(
        chunks=["I will ", "add them."],
        tool_calls=[_add_call('{"left": 2, "right": 3}')],
        usage=_USAGE,
    )
    with install(lambda _request: reply):
        events = [
            event
            async for event in tool_llm_call_stream("add 2 and 3", [_add_tool()], feature="chat")
        ]

    assert events[:-1] == [
        TextDeltaEvent("I will "),
        TextDeltaEvent("add them."),
    ]
    result = events[-1]
    assert isinstance(result, ToolCallResult)
    assert result.text == "I will add them."
    assert result.stop_reason == "tool_calls"
    assert result.usage.total_tokens == 7
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].validated == _AdditionArgs(left=2, right=3)


async def test_a_tool_only_turn_yields_no_text_events_and_records_no_text() -> None:
    """A forced tool call produces no prose; ``text`` is ``None``, not ``""``."""
    with install(lambda _request: Reply(tool_calls=[_add_call()])):
        events = [
            event async for event in tool_llm_call_stream("add", [_add_tool()], feature="chat")
        ]

    assert len(events) == 1
    result = events[0]
    assert isinstance(result, ToolCallResult)
    assert result.text is None


async def test_log_record_carries_the_tool_lane_fields_under_its_own_schema() -> None:
    reply = Reply(
        chunks=["hi"], tool_calls=[_add_call('{"left": 2, "right": 3}')], usage=_USAGE, cost=0.01
    )
    with install(lambda _request: reply), capturing_sink() as records:
        _ = [
            event
            async for event in tool_llm_call_stream(
                "add 2 and 3", [_add_tool()], feature="chat", label="panel"
            )
        ]

    assert len(records) == 1
    record = records[0]
    assert record.schema == "tools-stream"
    assert record.label == "panel"
    assert record.error is None
    # The three fields ``build_text_record`` cannot carry, which is why this
    # family builds its record by hand.
    assert record.tools is not None and len(record.tools) == 1
    assert record.tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "add", "arguments": '{"left": 2, "right": 3}'},
        }
    ]
    assert record.usage == {
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "total_tokens": 7,
        "cache_write_tokens": None,
        "cached_read_tokens": None,
    }
    assert record.approximate_cost == 0.01


async def test_taking_the_result_and_stopping_is_a_completed_call_not_an_abandonment() -> None:
    """The completion latch.

    Breaking out after the terminal result is *the* idiomatic consumer shape.
    Without the latch the ``GeneratorExit`` thrown into the suspended terminal
    yield reaches the abandonment arm, and every well-behaved consumer logs an
    error beside populated ``tool_calls`` — a self-contradictory record. Assert
    the positive property (a clean record naming the calls), not merely the
    absence of the marker.
    """
    reply = Reply(chunks=["hi"], tool_calls=[_add_call('{"left": 2, "right": 3}')])
    with install(lambda _request: reply), capturing_sink() as records:
        result: ToolCallResult | None = None
        stream = tool_llm_call_stream("add 2 and 3", [_add_tool()], feature="chat")
        async for event in stream:
            if isinstance(event, ToolCallResult):
                result = event
                break
        await stream.aclose()
        assert await flush_llm_logs_async()

    assert result is not None and len(result.tool_calls) == 1
    assert len(records) == 1
    assert records[0].error is None
    assert records[0].tool_calls is not None and len(records[0].tool_calls) == 1


async def test_abandoning_before_the_result_records_the_partial_transcript() -> None:
    """Leaving mid-prose is a real abandonment and still says so."""
    reply = Reply(chunks=["one ", "two ", "three"], tool_calls=[_add_call("{}")])
    with install(lambda _request: reply), capturing_sink() as records:
        stream = tool_llm_call_stream("go", [_add_tool()], feature="chat")
        async for _event in stream:
            break
        await stream.aclose()
        assert await flush_llm_logs_async()

    assert len(records) == 1
    assert records[0].error == STREAM_ABANDONED_ERROR
    assert cast("object", records[0].response) == {"text": "one ", "tool_calls": []}
    # No usage is claimed for a turn that never completed.
    assert records[0].usage is None


async def test_partly_malformed_round_keeps_the_good_calls() -> None:
    """The salvage contract reaches the streamed lane through the shared parser."""
    reply = Reply(
        tool_calls=[
            _add_call('{"left": 1, "right": 2}', id="call_ok"),
            _add_call("{not json", id="call_bad"),
        ]
    )
    with install(lambda _request: reply):
        events = [
            event async for event in tool_llm_call_stream("add", [_add_tool()], feature="chat")
        ]

    result = events[-1]
    assert isinstance(result, ToolCallResult)
    assert [call.id for call in result.tool_calls] == ["call_ok"]
    assert [error.call_id for error in result.invalid_calls] == ["call_bad"]


# The default budgets (transport 3, validation 2) without the backoff sleeps.
_NO_BACKOFF = RetryPolicy(backoff_base_seconds=0.0)

# Strictly validated, so a quoted integer is rejected but the arguments are
# still a JSON object the repair turn can replay.
_BAD_ARGS = '{"left": "1", "right": 1}'


def _malformed_then_good() -> Callable[[TransportRequest], Reply]:
    replies = iter(
        [
            Reply(tool_calls=[_add_call(_BAD_ARGS, id="call_bad")]),
            Reply(tool_calls=[_add_call('{"left": 1, "right": 2}', id="call_good")]),
        ]
    )
    return lambda _request: next(replies)


def _assert_repaired_retry(requests: Sequence[TransportRequest]) -> None:
    """Two requests; the second re-sent the prompt plus the rejected round."""
    assert len(requests) == 2
    first, second = requests
    assert first.repair is False
    assert second.repair is True
    assert second.prompt == first.prompt == "add"
    user, assistant, error, reminder = second.messages
    assert user == {"role": "user", "content": "add"}
    assert assistant == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_bad",
                "type": "function",
                "function": {"name": "add", "arguments": _BAD_ARGS},
            }
        ],
    }
    assert error["role"] == "tool"
    assert error["tool_call_id"] == "call_bad"
    assert error["content"].startswith("ERROR: ")
    assert reminder["role"] == "user"
    assert "Retry the rejected tool request" in cast("str", reminder["content"])


async def test_all_malformed_round_is_re_asked_with_repair_before_any_yield() -> None:
    """A tool-only round whose every call is malformed has yielded nothing, so
    it takes the buffered lane's validation allowance: a second request that
    carries the rejected call and its error, then the corrected turn."""
    with install(_malformed_then_good()) as installed, capturing_sink() as records:
        events = [
            event
            async for event in tool_llm_call_stream(
                "add", [_add_tool()], feature="chat", retry=_NO_BACKOFF
            )
        ]

    assert len(events) == 1
    result = events[0]
    assert isinstance(result, ToolCallResult)
    assert result.tool_calls[0].validated == _AdditionArgs(left=1, right=2)
    _assert_repaired_retry(installed.requests)
    # One logical call across both attempts. Both records keep the original
    # prompt; the repair attempt's request history shows what was actually sent.
    first, second = records
    assert first.call_id == second.call_id
    assert (first.attempt, second.attempt) == (1, 2)
    assert first.error is not None and first.error.startswith("ToolArgumentError")
    assert second.error is None
    assert first.prompt == second.prompt == "add"
    assert [len(record.requests) for record in records] == [1, 1]
    assert [record.requests[0]["repair"] for record in records] == [False, True]
    sent = installed.requests[1].messages
    logged = second.requests[0]["messages"]
    assert len(logged) == 4
    assert logged == list(sent)
    assert logged[2]["tool_call_id"] == "call_bad"


def test_sync_form_re_asks_an_all_malformed_round_the_same_way() -> None:
    with install(_malformed_then_good()) as installed:
        events = list(
            tool_llm_call_stream_sync("add", [_add_tool()], feature="chat", retry=_NO_BACKOFF)
        )

    assert len(events) == 1
    assert isinstance(events[0], ToolCallResult)
    assert events[0].tool_calls[0].validated == _AdditionArgs(left=1, right=2)
    _assert_repaired_retry(installed.requests)


async def test_all_malformed_rounds_exhaust_the_validation_allowance() -> None:
    """Two malformed rounds spend the default validation allowance of two; the
    error surfaces and no result, so nothing a host could execute, was ever
    yielded."""
    reply = Reply(tool_calls=[_add_call("{not json", id="call_bad")])
    events: list[TextDeltaEvent | ToolCallResult] = []
    with install(lambda _request: reply) as installed, pytest.raises(ToolArgumentError):
        async for event in tool_llm_call_stream(
            "add", [_add_tool()], feature="chat", retry=_NO_BACKOFF
        ):
            events.append(event)

    assert events == []
    assert len(installed.requests) == 2
    assert installed.requests[1].repair is True


@pytest.mark.parametrize(
    "policy",
    [
        pytest.param(RetryPolicy(max_attempts=1), id="max_attempts=1"),
        pytest.param(NO_RETRY, id="NO_RETRY"),
        pytest.param(
            RetryPolicy(validation_max_attempts=1, backoff_base_seconds=0.0),
            id="validation_max_attempts=1",
        ),
    ],
)
async def test_all_malformed_round_respects_the_attempt_ceiling(policy: RetryPolicy) -> None:
    reply = Reply(tool_calls=[_add_call("{not json", id="call_bad")])
    with install(lambda _request: reply) as installed, pytest.raises(ToolArgumentError):
        _ = [
            event
            async for event in tool_llm_call_stream(
                "add", [_add_tool()], feature="chat", retry=policy
            )
        ]

    assert len(installed.requests) == 1


async def test_prose_before_an_all_malformed_round_forbids_the_re_ask() -> None:
    """Once a delta has reached the consumer the stream cannot be restarted,
    even when the caller explicitly lists the error as retryable."""
    reply = Reply(chunks=["Adding."], tool_calls=[_add_call("{not json", id="call_bad")])
    policy = RetryPolicy(
        retry_on=(ToolArgumentError,),
        validation_retry_on=(ToolArgumentError,),
        backoff_base_seconds=0.0,
    )
    events: list[TextDeltaEvent | ToolCallResult] = []
    with install(lambda _request: reply) as installed, pytest.raises(ToolArgumentError):
        async for event in tool_llm_call_stream("add", [_add_tool()], feature="chat", retry=policy):
            events.append(event)

    assert events == [TextDeltaEvent("Adding.")]
    assert len(installed.requests) == 1


async def test_a_transport_failure_keeps_the_previous_repair() -> None:
    """Only a received round replaces the repair history, as on the buffered
    lane: a transport failure between rounds leaves it for the next attempt."""
    answers = iter(
        [
            Reply(tool_calls=[_add_call(_BAD_ARGS, id="call_bad")]),
            None,
            Reply(tool_calls=[_add_call('{"left": 1, "right": 2}', id="call_good")]),
        ]
    )

    def _answer(_request: TransportRequest) -> Reply:
        reply = next(answers)
        if reply is None:
            raise timeout_error()
        return reply

    with install(_answer) as installed:
        events = [
            event
            async for event in tool_llm_call_stream(
                "add", [_add_tool()], feature="chat", retry=_NO_BACKOFF
            )
        ]

    assert isinstance(events[-1], ToolCallResult)
    assert [request.repair for request in installed.requests] == [False, True, True]
    assert installed.requests[2].messages == installed.requests[1].messages


async def test_a_failed_attempt_records_the_provider_error() -> None:
    def _boom(_request: TransportRequest) -> Reply:
        raise RuntimeError("provider exploded")

    with install(_boom), capturing_sink() as records, pytest.raises(RuntimeError):
        _ = [
            event
            async for event in tool_llm_call_stream(
                "add", [_add_tool()], feature="chat", retry=NO_RETRY
            )
        ]

    assert len(records) == 1
    assert records[0].error == "RuntimeError: provider exploded"


# --------------------------------------------------------------------------
# Transport-level: the real ``astream_tools`` over a faked LiteLLM stream.
# --------------------------------------------------------------------------


@final
class _FakeChunk:
    """A stream frame in the shape LiteLLM produces (loose by design)."""

    def __init__(
        self,
        *,
        content: str | None = None,
        tool_calls: list[object] | None = None,
        finish_reason: str | None = None,
        usage: object = None,
    ) -> None:
        delta = MagicMock()
        delta.content = content
        delta.tool_calls = tool_calls
        choice = MagicMock()
        choice.delta = delta
        choice.finish_reason = finish_reason
        self.choices = [choice] if (content or tool_calls or finish_reason) else []
        self.usage = usage
        self._hidden_params: dict[str, object] = {}


@dataclass
class _DeltaFunction:
    name: str | None = None
    arguments: str | None = None


@dataclass
class _DeltaCall:
    index: int
    id: str | None = None
    function: _DeltaFunction = field(default_factory=_DeltaFunction)


@final
class _FakeUsage:
    def __init__(self, prompt: int, completion: int, total: int) -> None:
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.total_tokens = total


def _stream_provider() -> MagicMock:
    provider = MagicMock()
    provider.name = "openai"
    provider.model = "fake-model"
    provider.completion_kwargs = MagicMock(return_value={"api_key": "k"})
    provider.litellm_model = MagicMock(return_value="openai/fake")
    provider.reasoning_effort = None
    provider.supports_tool_choice = True
    return provider


def _readback(raw: object) -> tuple[object, object, object]:
    """Read an assembled call the way the parser does: id, name, arguments.

    Deliberately ``getattr`` over the attribute shape rather than the private
    ``_StreamedToolCall`` type — the contract the transport owes the parser is
    the shape, not the class, and asserting on the shape is what would catch a
    transport that started emitting dicts.
    """
    function = getattr(raw, "function", None)
    return (
        getattr(raw, "id", None),
        getattr(function, "name", None),
        getattr(function, "arguments", None),
    )


async def _drive_transport(
    chunks: list[_FakeChunk], **kwargs: object
) -> tuple[list[str | StreamedToolTurn], dict[str, object]]:
    """Run the real ``astream_tools`` over *chunks*; return items and request kwargs."""
    from llmkit import _litellm

    seen: dict[str, object] = {}

    @final
    class _FakeStream:
        def __aiter__(self) -> AsyncIterator[_FakeChunk]:
            async def _gen() -> AsyncIterator[_FakeChunk]:
                for chunk in chunks:
                    yield chunk

            return _gen()

    async def _fake_acompletion(**request: object) -> _FakeStream:
        seen.update(request)
        return _FakeStream()

    with patch("llmkit._litellm.litellm.acompletion", side_effect=_fake_acompletion):
        items = [
            item
            async for item in _litellm.astream_tools(
                "hi",
                [_add_tool()],
                tool_choice=None,
                temperature=None,
                model=None,
                provider=_stream_provider(),
                **kwargs,  # pyright: ignore[reportArgumentType]
            )
        ]
    return items, seen


async def test_transport_requests_usage_on_the_stream() -> None:
    """The usage request, asserted positively; ``astream_text`` sends the same.

    Measured 2026-08-29 on live Vertex, Anthropic, OpenAI, OpenRouter, Google
    AI Studio and DeepSeek: every one accepts the parameter and reports real
    token counts back, which is what keeps the terminal result's ``usage``, the
    log record and the TPM debit populated.
    """
    _items, request = await _drive_transport([_FakeChunk(content="hi", finish_reason="stop")])

    assert request["stream"] is True
    assert request["stream_options"] == {"include_usage": True}
    tools_sent = request["tools"]
    assert isinstance(tools_sent, list)
    assert len(cast("list[object]", tools_sent)) == 1


async def test_transport_assembles_argument_fragments_by_cumulative_index() -> None:
    """Two calls, arguments split across frames, ids and names arriving once."""
    chunks = [
        _FakeChunk(tool_calls=[_DeltaCall(0, "call_a", _DeltaFunction("add", '{"left":'))]),
        _FakeChunk(tool_calls=[_DeltaCall(0, None, _DeltaFunction(None, ' 1, "right": 2}'))]),
        _FakeChunk(tool_calls=[_DeltaCall(1, "call_b", _DeltaFunction("add", '{"left": 3,'))]),
        _FakeChunk(tool_calls=[_DeltaCall(1, None, _DeltaFunction(None, ' "right": 4}'))]),
        _FakeChunk(finish_reason="tool_calls"),
    ]
    items, _request = await _drive_transport(chunks)

    turn = items[-1]
    assert isinstance(turn, StreamedToolTurn)
    assert turn.stop_reason == "tool_calls"
    assembled = [_readback(call) for call in turn.raw_calls]
    assert assembled == [
        ("call_a", "add", '{"left": 1, "right": 2}'),
        ("call_b", "add", '{"left": 3, "right": 4}'),
    ]


async def test_transport_normalises_a_no_argument_call_to_an_empty_object() -> None:
    """A route that streams no argument fragments still parses like the buffered one."""
    chunks = [
        _FakeChunk(tool_calls=[_DeltaCall(0, "call_a", _DeltaFunction("add", None))]),
        _FakeChunk(finish_reason="tool_calls"),
    ]
    items, _request = await _drive_transport(chunks)

    turn = items[-1]
    assert isinstance(turn, StreamedToolTurn)
    assert _readback(turn.raw_calls[0])[2] == "{}"


async def test_transport_reads_usage_from_the_final_choiceless_frame() -> None:
    """``include_usage`` puts usage on a frame that carries no choices at all."""
    chunks = [
        _FakeChunk(content="hi"),
        _FakeChunk(finish_reason="stop"),
        _FakeChunk(usage=_FakeUsage(11, 22, 33)),
    ]
    items, _request = await _drive_transport(chunks)

    turn = items[-1]
    assert isinstance(turn, StreamedToolTurn)
    assert turn.usage == WireUsage(11, 22, 33)


@pytest.mark.parametrize(
    "tool_choice", ["none", "required", ToolName("add")], ids=["none", "required", "named"]
)
async def test_transport_rejects_tool_choice_on_a_route_without_support(
    tool_choice: ToolChoice,
) -> None:
    """The transport backstop shares the public calls' guard.

    Without it the streaming surface would silently accept what the buffered
    one rejects before any request.
    """
    from llmkit import _litellm

    provider = _stream_provider()
    provider.supports_tool_choice = False

    with patch("llmkit._litellm.litellm.acompletion") as acompletion:
        with pytest.raises(ToolChoiceUnsupportedError, match="does not support tool_choice"):
            _ = [
                item
                async for item in _litellm.astream_tools(
                    "hi",
                    [_add_tool()],
                    tool_choice=tool_choice,
                    temperature=None,
                    model=None,
                    provider=provider,
                )
            ]
    acompletion.assert_not_called()


async def test_transport_sends_auto_on_a_route_without_support() -> None:
    """``"auto"`` is what such a route does anyway, so it goes out unchanged."""
    from llmkit import _litellm

    provider = _stream_provider()
    provider.supports_tool_choice = False
    seen: dict[str, object] = {}

    @final
    class _FakeStream:
        def __aiter__(self) -> AsyncIterator[_FakeChunk]:
            async def _gen() -> AsyncIterator[_FakeChunk]:
                yield _FakeChunk(content="hi")

            return _gen()

    async def _fake_acompletion(**request: object) -> _FakeStream:
        seen.update(request)
        return _FakeStream()

    with patch("llmkit._litellm.litellm.acompletion", side_effect=_fake_acompletion):
        items = [
            item
            async for item in _litellm.astream_tools(
                "hi",
                [_add_tool()],
                tool_choice="auto",
                temperature=None,
                model=None,
                provider=provider,
            )
        ]
    assert items[0] == "hi"
    assert seen["tool_choice"] == "auto"


async def test_stream_runs_auto_on_ollama() -> None:
    """On a real ``OllamaProvider``, ``"auto"`` streams, and the request records it."""
    with install(lambda _request: Reply.text("hi")) as installed, capturing_sink() as records:
        events = [
            event
            async for event in tool_llm_call_stream(
                "hi",
                [_add_tool()],
                feature="tool-stream",
                provider=make_provider(Provider.OLLAMA),
                tool_choice="auto",
            )
        ]
    assert isinstance(events[-1], ToolCallResult)
    assert [request.tool_choice for request in installed.requests] == ["auto"]
    assert len(records) == 1
    assert records[0].error is None


@pytest.mark.parametrize(
    "tool_choice", ["none", "required", ToolName("add")], ids=["none", "required", "named"]
)
async def test_stream_refuses_unsupported_tool_choice_on_ollama_before_any_attempt(
    tool_choice: ToolChoice,
) -> None:
    """On a real ``OllamaProvider`` the refusal precedes the first attempt: no
    request, no log record, and so no retry."""
    with install(lambda _request: Reply.text("unreachable")) as installed:
        with capturing_sink() as records:
            with pytest.raises(ToolChoiceUnsupportedError, match="does not support tool_choice"):
                async for _event in tool_llm_call_stream(
                    "hi",
                    [_add_tool()],
                    feature="tool-stream",
                    provider=make_provider(Provider.OLLAMA),
                    tool_choice=tool_choice,
                ):
                    pass
    assert installed.requests == []
    assert records == []


async def test_transport_ignores_choiceless_keepalive_frames() -> None:
    """The Gemini empty-``choices`` frame must not raise out of the loop."""
    chunks = [_FakeChunk(), _FakeChunk(content="hi"), _FakeChunk()]
    items, _request = await _drive_transport(chunks)

    assert items[0] == "hi"
    assert isinstance(items[-1], StreamedToolTurn)


async def test_cancelling_the_consumer_records_cancellation() -> None:
    """Cancellation mid-stream reaches the sink with its own error."""
    park = asyncio.Event()
    first = asyncio.Event()

    def _parking(*_args: object, **_kwargs: object) -> AsyncIterator[object]:
        async def _gen() -> AsyncIterator[object]:
            yield "a"
            _ = await park.wait()
            yield "b"  # pragma: no cover - the consumer is cancelled first

        return _gen()

    async def _consume() -> None:
        async for _event in tool_llm_call_stream(
            "go", [_add_tool()], feature="chat", provider=provider_mock()
        ):
            first.set()

    with (
        quiet_logging(),
        patch("llmkit._litellm.astream_tools", side_effect=_parking),
        capturing_sink() as records,
    ):
        task = asyncio.create_task(_consume())
        async with asyncio.timeout(2):
            _ = await first.wait()
        _ = task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await flush_llm_logs_async()

    assert any(record.error == "CancelledError" for record in records)


async def test_transport_prices_the_tool_stream_end() -> None:
    from litellm.types.utils import Usage

    with patch("llmkit._litellm.litellm.completion_cost", return_value=0.012):
        items, _ = await _drive_transport(
            [
                _FakeChunk(content="hi"),
                _FakeChunk(usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)),
            ]
        )
    turn = items[-1]
    assert isinstance(turn, StreamedToolTurn)
    assert turn.approximate_cost == 0.012
    assert turn.usage == WireUsage(10, 5, 15)


async def test_duration_stops_at_turn_assembly() -> None:
    """Advance only the recording clock, including time spent building the result."""
    now = 10.0

    def timed[**P](build: Callable[P, ToolCallResult]) -> Callable[P, ToolCallResult]:
        def assemble(*args: P.args, **kwargs: P.kwargs) -> ToolCallResult:
            nonlocal now
            result = build(*args, **kwargs)
            now += 0.25
            return result

        return assemble

    with (
        install(lambda _r: Reply(tool_calls=[_add_call()])),
        capture_llm_records() as records,
        patch("llmkit.calls.tool_stream.time", SimpleNamespace(monotonic=lambda: now)),
        patch("llmkit.calls.tool_stream.ToolCallResult", timed(ToolCallResult)),
    ):
        stream = tool_llm_call_stream("add", [_add_tool()], feature="chat")
        assert isinstance(await anext(stream), ToolCallResult)
        now += 5.0
        await stream.aclose()
    assert records[0].duration_ms == 250.0
