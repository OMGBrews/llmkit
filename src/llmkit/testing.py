"""A supported fake transport for testing code built on llmkit.

Install a fake with :func:`install` and every llmkit call made while it is in
place is answered by the fake instead of a provider::

    from llmkit.testing import Reply, TransportRequest, install


    def fake(request: TransportRequest) -> Reply:
        if request.feature == "summary":
            return Reply.json(Summary(text="short"))
        return Reply.text("hello")


    with install(fake):
        run_the_app()

A decision call (:func:`~llmkit.decision_llm_call`) is answered by a separate
function passed as ``decide=``, which receives a :class:`DecisionRequest` and
returns a :class:`DecisionReply`; a fake for chat calls alone needs none::

    def decide(request: DecisionRequest) -> DecisionReply:
        return DecisionReply({"spam": PredicateAnswer(probability=0.97)})


    with install(fake, decide=decide):
        run_the_app()

The fake receives one :class:`TransportRequest` per provider round trip,
carrying the call's identity (``feature``, ``label``, call kind, ``call_id``,
``attempt``), its inputs, and the effective model settings. It returns a
:class:`Reply` or raises; it may be a plain function or a coroutine function.
The helpers :func:`rate_limit_error`, :func:`service_unavailable_error`,
:func:`server_error` and :func:`timeout_error` build the exceptions real
providers raise, so retry, back-off, adaptive concurrency and the circuit
breaker treat them exactly as they treat a real provider's.

The fake replaces only the provider round trip. Everything around it still
runs: option merging, the response cache, the rate limiter and circuit
breaker, retry, schema parsing and in-call repair, tool-argument parsing, and
call logging. Consequences worth knowing:

- **Process-wide.** One slot holds the installed fake, so it reaches the sync
  API and threads the application starts itself. Concurrent tests in one
  process share it. Nested installs stack; leaving a block restores the
  previous fake.
- **The cache sits above the fake.** A cache hit, and an identical request
  that joins one already in flight, never reach it.
- **A provider is still built.** A call made without ``provider=`` needs a
  registered config, and a key-based provider raises without a key. Either
  pass a provider per call, which needs no registration (a key-based one
  built with :func:`~llmkit.make_provider` takes any placeholder ``api_key``,
  since no request leaves the process; a key-based :class:`~llmkit.Provider`
  member builds from the environment, so set its variable to a placeholder;
  ``Provider.OLLAMA`` needs nothing), or register one that needs no key, such
  as Ollama.
- **No mid-stream failure.** A fake can fail a streaming call only before its
  first chunk.
- **Records say a fake answered.** Every call record built while a fake is
  installed, a cache hit's included, carries ``transport: "fake"`` rather than
  ``"provider"``, in the YAML body and on the ``index.jsonl`` line.

This module imports neither LiteLLM nor pytest.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType, TracebackType
from typing import Final, Self, override

import httpx
import openai
from pydantic import BaseModel

from llmkit._durations import duration
from llmkit._snapshot import snapshot_data, snapshot_tools
from llmkit._transport import (
    CallContext,
    CallKind,
    DecisionContext,
    WireChunk,
    WireDecision,
    WireFunction,
    WireRefusal,
    WireResponse,
    WireStreamEnd,
    WireToolCall,
    WireToolFragment,
    WireUsage,
    push_double,
    remove_double,
)
from llmkit._types import ChatMessage, ReasoningEffort
from llmkit.decisions import DecisionAnswer, DecisionQuestion, answer_matches
from llmkit.exceptions import ServiceUnavailableError
from llmkit.tools import TokenUsage, ToolChoice, ToolDefinition

__all__ = [
    "REFUSED",
    "CallKind",
    "DecisionFake",
    "DecisionReply",
    "DecisionRequest",
    "Fake",
    "FakeToolCall",
    "FakeTransport",
    "Reply",
    "TransportRequest",
    "install",
    "rate_limit_error",
    "server_error",
    "service_unavailable_error",
    "timeout_error",
]


@dataclass(frozen=True)
class TransportRequest:
    """One provider round trip, as a fake sees it.

    Attributes:
        kind: Which call family is asking: ``"structured"``, ``"text"``,
            ``"tool"``, ``"text_stream"`` or ``"tool_stream"``. A decision
            call reaches the ``decide=`` function as a :class:`DecisionRequest`
            instead.
        feature: The caller's ``feature``.
        label: The caller's ``label``, or ``None``.
        call_id: The logical call's id, the same as the call log record's.
        attempt: The absolute attempt number, the same as the call log
            record's. A retried call reaches the fake once per attempt.
        repair: ``True`` for a structured call's in-attempt schema repair or
            a tool re-ask, buffered or streamed, carrying rejected calls and
            their errors.
        prompt: The caller's prompt as given: a string, or a tuple of messages,
            without any library-added repair history.
        messages: The messages sent to the provider. They differ from
            ``prompt`` when structured output adds schema instructions or a
            failed answer, or a tool re-ask adds a rejected round.
        output_schema: The structured output model, or the compose schema of a
            tool call; otherwise ``None``.
        tools: The tool definitions offered (tool kinds only).
        tool_choice: The caller's tool choice (tool kinds only).
        model: The resolved, provider-routed model id.
        provider: The provider's name.
        temperature: The temperature the call requested, or ``None``.
        timeout: The call's per-request timeout in seconds, or ``None``. The
            fake answers under it, as a provider does: a :class:`Reply`
            whose ``delay`` outlasts it raises ``TimeoutError``.
        max_tokens: The output-token cap, or ``None``.
        reasoning_effort: The effective reasoning effort, or ``None``.
        service_tier: The service tier the call asked for, as the host wrote
            it (``"priority"``, not the provider's translation of it), or
            ``None`` when it asked for none.
    """

    kind: CallKind
    feature: str | None
    label: str | None
    call_id: str | None
    attempt: int | None
    repair: bool
    prompt: str | tuple[ChatMessage, ...]
    messages: tuple[ChatMessage, ...]
    output_schema: type[BaseModel] | None
    tools: tuple[ToolDefinition, ...]
    tool_choice: ToolChoice | None
    model: str
    provider: str
    temperature: float | None
    timeout: float | None
    max_tokens: int | None
    reasoning_effort: ReasoningEffort | None
    service_tier: str | None = None


@dataclass(frozen=True)
class FakeToolCall:
    """A tool call for a :class:`Reply` to request.

    ``arguments`` is a mapping, serialized as JSON, or a raw string passed
    through as the provider would send it, so malformed arguments exercise the
    real parsing. ``id`` defaults to ``call_<n>``, ``n`` being the call's
    position in the reply.
    """

    name: str
    arguments: Mapping[str, object] | str = field(default_factory=dict[str, object])
    id: str | None = None


@dataclass(frozen=True)
class Reply:
    """A fake's answer to one round trip, for every call kind.

    Attributes:
        content: The answer text. A structured call parses it, so raw JSON
            runs the real parsing and schema repair. ``None`` when ``chunks``
            supplies it, or when the answer is tool calls alone.
        tool_calls: Tool calls to request (tool kinds).
        finish_reason: LiteLLM's mapped finish reason. ``None`` means
            ``"tool_calls"`` when tool calls are present, otherwise ``"stop"``.
            ``"length"`` raises :class:`~llmkit.OutputLimitError` on every
            call kind; ``"content_filter"`` raises
            :class:`~llmkit.ContentFilterError`. Streams deliver text first.
        native_finish_reason: The provider's original reason, after LiteLLM's
            normalization boundary. Set explicitly to test preserved natives;
            the fake does not perform LiteLLM's provider mapping.
        service_tier: The service tier the provider reports serving, as the
            call record's ``served_service_tier`` records it, or ``None`` for
            a response that reports none. A stream reports it on its final
            frame.
        usage: Token usage to report, or ``None``. It is debited from the
            tokens-per-minute limiter like a provider's.
        cost: Finite nonnegative cost to report, or ``None``; bools are invalid.
        delay: Seconds to wait before answering, inside the rate-limiter slot
            and under the request's ``timeout``, which cuts a longer wait off.
            Must be finite and nonnegative, and cannot be a bool. Invalid
            delay or cost raises ``ValueError`` at construction.
        chunks: Explicit text deltas for a streaming call. When omitted,
            ``content`` is split into word-sized deltas. Buffered calls answer
            with their concatenation.
        no_choice: Answer a buffered call with a degenerate response that
            carries no choices at all, as a provider occasionally does. A
            structured call, and a tool call with ``output_schema=``, raises
            :class:`~llmkit.StructuredOutputError`; a text call and a plain
            tool call treat it as an empty answer. Requires no ``content``,
            ``tool_calls``, ``chunks``, ``native_finish_reason`` or
            ``service_tier``.
    """

    content: str | None = None
    tool_calls: Sequence[FakeToolCall] = ()
    finish_reason: str | None = None
    usage: TokenUsage | None = None
    cost: float | None = None
    delay: float = 0.0
    chunks: Sequence[str] | None = None
    no_choice: bool = False
    native_finish_reason: str | None = None
    service_tier: str | None = None

    def __post_init__(self) -> None:
        _ = duration(self.delay, "Reply.delay")
        if self.cost is not None:
            _ = duration(self.cost, "Reply.cost")
        if self.no_choice and (
            self.content is not None
            or self.tool_calls
            or self.chunks is not None
            or self.native_finish_reason is not None
            or self.service_tier is not None
        ):
            raise ValueError(
                "Reply.no_choice carries no content, tool_calls, chunks, native finish reason "
                + "or service tier"
            )
        if (
            self.chunks is not None
            and self.content is not None
            and "".join(self.chunks) != self.content
        ):
            raise ValueError("Reply.chunks must concatenate to Reply.content")

    @classmethod
    def text(
        cls,
        text: str,
        *,
        finish_reason: str | None = None,
        native_finish_reason: str | None = None,
        service_tier: str | None = None,
        usage: TokenUsage | None = None,
        cost: float | None = None,
        delay: float = 0.0,
    ) -> Reply:
        """A plain-text answer, also the way to send raw JSON to a structured call."""
        return cls(
            content=text,
            finish_reason=finish_reason,
            native_finish_reason=native_finish_reason,
            service_tier=service_tier,
            usage=usage,
            cost=cost,
            delay=delay,
        )

    @classmethod
    def json(
        cls,
        instance: BaseModel,
        *,
        finish_reason: str | None = None,
        native_finish_reason: str | None = None,
        service_tier: str | None = None,
        usage: TokenUsage | None = None,
        cost: float | None = None,
        delay: float = 0.0,
    ) -> Reply:
        """*instance* serialized with ``model_dump_json(by_alias=True)``.

        The structured call parses it back with the real parser, strictly. This
        is a re-serialization, so a model whose dump cannot be read back
        (computed fields with ``extra="forbid"``, a serialization-only alias,
        an excluded required field, ``SecretStr``, a value-changing
        serializer), or whose validator transforms its input, does not give
        back the same answer; send the JSON the model would send with
        :meth:`text` instead.
        """
        return cls.text(
            instance.model_dump_json(by_alias=True),
            finish_reason=finish_reason,
            native_finish_reason=native_finish_reason,
            service_tier=service_tier,
            usage=usage,
            cost=cost,
            delay=delay,
        )


def _reply_text(reply: Reply) -> str | None:
    if reply.content is not None:
        return reply.content
    return "".join(reply.chunks) if reply.chunks is not None else None


def _reply_deltas(reply: Reply) -> list[str]:
    if reply.chunks is not None:
        return [chunk for chunk in reply.chunks if chunk]
    # Each word with the whitespace after it, so the deltas join back exactly.
    return re.findall(r"\S+\s*|\s+", reply.content or "")


def _reply_tool_calls(reply: Reply) -> tuple[WireToolCall, ...]:
    return tuple(
        WireToolCall(
            id=call.id if call.id is not None else f"call_{position}",
            function=WireFunction(
                name=call.name,
                arguments=(
                    call.arguments
                    if isinstance(call.arguments, str)
                    else json.dumps(dict(call.arguments))
                ),
            ),
        )
        for position, call in enumerate(reply.tool_calls)
    )


def _reply_finish_reason(reply: Reply) -> str:
    if reply.finish_reason is not None:
        return reply.finish_reason
    return "tool_calls" if reply.tool_calls else "stop"


def _reply_usage(reply: Reply | DecisionReply) -> WireUsage:
    if reply.usage is None:
        return WireUsage()
    return WireUsage(
        prompt_tokens=reply.usage.prompt_tokens,
        completion_tokens=reply.usage.completion_tokens,
        total_tokens=reply.usage.total_tokens,
        cache_write_tokens=reply.usage.cache_write_tokens,
        cached_read_tokens=reply.usage.cached_read_tokens,
    )


@dataclass(frozen=True)
class DecisionRequest:
    """One decision round trip, as a ``decide=`` fake sees it.

    Attributes:
        feature: The caller's ``feature``.
        label: The caller's ``label``, or ``None``.
        call_id: The logical call's id, the same as the call log record's.
        attempt: The absolute attempt number, the same as the call log
            record's. A retried call reaches the fake once per attempt.
        input: The text the questions are about.
        questions: The questions, keyed by name, in the caller's order.
        model: The resolved, provider-routed model id
            (``"gemini/gemini-decision-1"`` by default).
        provider: The provider's name.
        timeout: The call's per-request timeout in seconds, or ``None``.
        kind: Always ``"decision"``.
    """

    feature: str | None
    label: str | None
    call_id: str | None
    attempt: int | None
    input: str
    questions: Mapping[str, DecisionQuestion]
    model: str
    provider: str
    timeout: float | None
    kind: CallKind = "decision"


class _Refused:
    """The type of :data:`REFUSED`; matched by type, so a copy still refuses."""

    @override
    def __repr__(self) -> str:
        return "REFUSED"


REFUSED: Final = _Refused()
"""Put in :attr:`DecisionReply.answers` to make the provider refuse a question.

A question left out of the reply is refused too, as LiteLLM refuses a
question the provider did not answer; so is an answer of the wrong kind.
"""


@dataclass(frozen=True)
class DecisionReply:
    """A ``decide=`` fake's answer to one decision round trip.

    Attributes:
        answers: Answers keyed by question name: a
            :class:`~llmkit.PredicateAnswer`, :class:`~llmkit.ChoiceAnswer` or
            :class:`~llmkit.ScoreAnswer`, or :data:`REFUSED`. A question with no
            entry, or with an answer of another kind, is refused. A name that is
            not one of the request's questions raises ``ValueError`` when the
            reply is used.
        usage: Token usage to report, or ``None``. It is debited from the
            tokens-per-minute limiter like a provider's.
        cost: Finite nonnegative cost to report, or ``None``; bools are invalid.
        delay: Seconds to wait before answering, inside the rate-limiter slot
            and under the request's ``timeout``. Finite and nonnegative.
    """

    answers: Mapping[str, DecisionAnswer | _Refused]
    usage: TokenUsage | None = None
    cost: float | None = None
    delay: float = 0.0

    def __post_init__(self) -> None:
        _ = duration(self.delay, "DecisionReply.delay")
        if self.cost is not None:
            _ = duration(self.cost, "DecisionReply.cost")


DecisionFake = Callable[[DecisionRequest], DecisionReply | Awaitable[DecisionReply]]
"""What :func:`install` accepts as ``decide=``: a function or coroutine function."""


def _public_decision_request(call: DecisionContext) -> DecisionRequest:
    return DecisionRequest(
        feature=call.feature,
        label=call.label,
        call_id=call.call_id,
        attempt=call.attempt,
        input=call.input,
        questions=MappingProxyType(dict(call.questions)),
        model=call.model,
        provider=call.provider,
        timeout=call.timeout,
    )


def _wire_decision(reply: DecisionReply, questions: Mapping[str, DecisionQuestion]) -> WireDecision:
    unknown = [name for name in reply.answers if name not in questions]
    if unknown:
        raise ValueError(
            f"DecisionReply answers questions the request did not ask: {unknown!r}; "
            + f"asked {list(questions)!r}"
        )
    answers: dict[str, DecisionAnswer | WireRefusal] = {}
    for name, question in questions.items():
        answer = reply.answers.get(name, REFUSED)
        if isinstance(answer, _Refused) or not answer_matches(question, answer):
            answers[name] = WireRefusal()
        else:
            answers[name] = answer
    return WireDecision(answers=answers, usage=_reply_usage(reply), cost=reply.cost)


Fake = Callable[[TransportRequest], Reply | Awaitable[Reply]]
"""What :func:`install` accepts: a function or coroutine function answering one request."""


def _public_request(call: CallContext) -> TransportRequest:
    """Map the transport's private context to the fake's request, copying inputs."""
    return TransportRequest(
        kind=call.kind,
        feature=call.feature,
        label=call.label,
        call_id=call.call_id,
        attempt=call.attempt,
        repair=call.repair,
        prompt=call.prompt
        if isinstance(call.prompt, str)
        else tuple(snapshot_data(list(call.prompt))),
        messages=tuple(snapshot_data(list(call.messages))),
        output_schema=call.output_schema,
        tools=tuple(snapshot_tools(call.tools)),
        tool_choice=call.tool_choice,
        model=call.model,
        provider=call.provider,
        temperature=call.temperature,
        timeout=call.timeout,
        max_tokens=call.max_tokens,
        reasoning_effort=call.reasoning_effort,
        service_tier=call.service_tier,
    )


class _Double:
    """The :class:`~llmkit._transport.TransportDouble` wrapping one installed fake."""

    def __init__(self, fake: Fake | None, decide: DecisionFake | None = None) -> None:
        self._fake: Fake | None = fake
        self._decide: DecisionFake | None = decide
        # Not reset in a forked child: a fake is test-only, and this lock is
        # held only to record or copy one request.
        self._lock: threading.Lock = threading.Lock()
        self._requests: list[TransportRequest] = []
        self._decision_requests: list[DecisionRequest] = []

    def snapshot(self) -> list[TransportRequest]:
        with self._lock:
            return list(self._requests)

    def decision_snapshot(self) -> list[DecisionRequest]:
        with self._lock:
            return list(self._decision_requests)

    async def decide(self, call: DecisionContext) -> WireDecision:
        if self._decide is None:
            raise TypeError(
                "this llmkit.testing fake has no decide= function, so it cannot answer "
                + "a decision call; pass install(..., decide=...)"
            )
        request = _public_decision_request(call)
        with self._lock:
            self._decision_requests.append(request)
        answer = self._decide(request)
        reply = await answer if inspect.isawaitable(answer) else answer
        if not isinstance(reply, DecisionReply):  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped fakes
            raise TypeError(f"a decide= fake must return DecisionReply, not {type(reply).__name__}")
        if reply.delay:
            await asyncio.sleep(reply.delay)
        return _wire_decision(reply, call.questions)

    async def _reply(self, call: CallContext) -> Reply:
        if self._fake is None:
            raise TypeError(
                "this llmkit.testing fake has only a decide= function, so it cannot "
                + f"answer a {call.kind} call"
            )
        request = _public_request(call)
        with self._lock:
            self._requests.append(request)
        answer = self._fake(request)
        reply = await answer if inspect.isawaitable(answer) else answer
        if not isinstance(reply, Reply):  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped fakes
            raise TypeError(f"a fake transport must return Reply, not {type(reply).__name__}")
        if reply.delay:
            await asyncio.sleep(reply.delay)
        return reply

    async def respond(self, call: CallContext) -> WireResponse:
        reply = await self._reply(call)
        if reply.no_choice:
            return WireResponse(has_choice=False, usage=_reply_usage(reply), cost=reply.cost)
        return WireResponse(
            text=_reply_text(reply),
            tool_calls=_reply_tool_calls(reply),
            finish_reason=_reply_finish_reason(reply),
            native_finish_reason=reply.native_finish_reason,
            usage=_reply_usage(reply),
            cost=reply.cost,
            service_tier=reply.service_tier,
        )

    async def stream(self, call: CallContext) -> AsyncIterator[WireChunk | WireStreamEnd]:
        reply = await self._reply(call)
        for delta in _reply_deltas(reply):
            yield WireChunk(text=delta)
        for position, tool_call in enumerate(_reply_tool_calls(reply)):
            yield WireChunk(
                tool_fragments=(
                    WireToolFragment(
                        index=position,
                        id=tool_call.id,
                        name=tool_call.function.name,
                        arguments=tool_call.function.arguments,
                    ),
                )
            )
        yield WireChunk(
            finish_reason=_reply_finish_reason(reply),
            native_finish_reason=reply.native_finish_reason,
            cost=reply.cost,
            service_tier=reply.service_tier,
        )
        yield WireStreamEnd(usage=_reply_usage(reply), cost=reply.cost)


class FakeTransport:
    """An installed fake: a context manager for ``with`` and ``async with``.

    Entering installs the fake above any already installed; leaving removes it
    and restores the previous one. :attr:`requests` lists every chat request the
    fake has received, in arrival order, and :attr:`decision_requests` every
    decision request.

    *fake* answers the chat call families and *decide* answers decision calls;
    either may be omitted, and a call whose function is missing raises
    ``TypeError``. At least one is required.
    """

    def __init__(self, fake: Fake | None = None, *, decide: DecisionFake | None = None) -> None:
        if fake is None and decide is None:
            raise TypeError("FakeTransport needs a fake, a decide= function, or both")
        self._double: _Double = _Double(fake, decide)

    @property
    def requests(self) -> list[TransportRequest]:
        """A snapshot of the chat requests this fake has received."""
        return self._double.snapshot()

    @property
    def decision_requests(self) -> list[DecisionRequest]:
        """A snapshot of the decision requests this fake has received."""
        return self._double.decision_snapshot()

    def __enter__(self) -> Self:
        push_double(self._double)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        remove_double(self._double)

    async def __aenter__(self) -> Self:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.__exit__(exc_type, exc, traceback)


def install(fake: Fake | None = None, *, decide: DecisionFake | None = None) -> FakeTransport:
    """Answer llmkit's provider round trips with *fake* inside a ``with`` block.

    Usable as ``with install(fake):`` or ``async with install(fake):``. With
    no fake installed, the real transport runs. *decide* answers decision
    calls (:func:`~llmkit.decision_llm_call`); pass it alone to fake only
    those, or beside *fake*.
    """
    return FakeTransport(fake, decide=decide)


# A placeholder request for the simulated responses: httpx and the openai
# error types read the request off a response.
_SIMULATED_REQUEST = httpx.Request("POST", "https://llmkit.testing/simulated")


def _response(status: int, retry_after: float | None) -> httpx.Response:
    headers = {"retry-after": f"{retry_after:g}"} if retry_after is not None else {}
    return httpx.Response(status, headers=headers, request=_SIMULATED_REQUEST)


def rate_limit_error(retry_after: float | None = None) -> openai.RateLimitError:
    """A provider 429, optionally asking the client to wait *retry_after* seconds.

    Retried with back-off (honoring the ``Retry-After`` header), and a
    throttle signal for adaptive concurrency and the circuit breaker.
    """
    return openai.RateLimitError(
        "Rate limit exceeded (simulated by llmkit.testing)",
        response=_response(429, retry_after),
        body=None,
    )


def service_unavailable_error(retry_after: float | None = None) -> ServiceUnavailableError:
    """A provider 503 as llmkit raises it: retried, and a throttle signal."""
    return ServiceUnavailableError(
        "Service unavailable (simulated by llmkit.testing)",
        provider=None,
        model=None,
        response=_response(503, retry_after),
    )


def server_error() -> openai.InternalServerError:
    """A provider 500: retried, but not a throttle signal."""
    return openai.InternalServerError(
        "Internal server error (simulated by llmkit.testing)",
        response=_response(500, None),
        body=None,
    )


def timeout_error() -> openai.APITimeoutError:
    """A request timeout: retried, but not a throttle signal."""
    return openai.APITimeoutError(request=_SIMULATED_REQUEST)
