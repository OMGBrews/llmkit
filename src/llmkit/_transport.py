"""llmkit's own transport boundary types.

The request, response and stream-chunk shapes that pass between the call
transports in :mod:`llmkit._litellm` and whatever answers them. The LiteLLM
adapter is the only code that builds these from LiteLLM objects. Everything
after it reads only these types. This module imports nothing from LiteLLM,
so the public testing transport (:mod:`llmkit.testing`) can build the same
shapes without loading it.

They are private: :class:`WireRequest` carries the provider-routed request
kwargs, credentials included. The public request a test fake receives is a
separate, credential-free type, mapped one way from :class:`CallContext`.
This module also holds the slot through which :mod:`llmkit.testing`
installs a :class:`TransportDouble`.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel

from llmkit._types import ChatMessage, ReasoningEffort
from llmkit._types import WireUsage as WireUsage
from llmkit.decisions import DecisionAnswer, DecisionQuestion
from llmkit.logging.record import RequestSnapshot
from llmkit.tools import ToolChoice, ToolDefinition

CallKind = Literal["structured", "text", "tool", "text_stream", "tool_stream", "decision"]


@dataclass(frozen=True)
class WireFunction:
    """A tool call's function half; a field that did not arrive as ``str`` is ``None``."""

    name: str | None
    arguments: str | None


@dataclass(frozen=True)
class WireToolCall:
    """One complete tool call.

    The ``.id`` / ``.function.name`` / ``.function.arguments`` shape is the one
    :func:`~llmkit.calls._shared.parse_tool_calls` reads, so buffered, streamed
    and faked calls share one parser and one set of malformed-call errors.
    """

    id: str | None
    function: WireFunction


@dataclass(frozen=True)
class WireResponse:
    """One buffered completion.

    ``has_choice`` is false for a degenerate response with no choices, which
    the text and tool lanes treat as an empty answer. ``text`` is ``None`` when
    the message carried no text content, distinct from an empty string.
    ``service_tier`` is the tier the provider reported serving, verbatim, or
    ``None`` when the response reported none.
    """

    has_choice: bool = True
    text: str | None = None
    tool_calls: tuple[WireToolCall, ...] = ()
    finish_reason: str | None = None
    native_finish_reason: str | None = None
    usage: WireUsage = field(default_factory=WireUsage)
    cost: float | None = None
    service_tier: str | None = None


@dataclass
class ServiceTiers:
    """One attempt's requested and served service tier, for its call record.

    Mutable on purpose: the call layer holds the instance it got from
    :func:`llmkit._litellm.begin_service_tiers` as a plain local, and the
    adapter fills the same instance in — ``requested`` once the request
    arguments are merged, ``served`` as each response or stream frame
    reports one. A record built in a ``finally`` therefore sees whatever the
    attempt got as far as delivering, whether it returned, raised, or was
    cancelled, and a stream's record is unaffected by the consumer's own
    llmkit calls between chunks.
    """

    requested: str | None = None
    served: str | None = None


@dataclass(frozen=True)
class WireToolFragment:
    """A piece of one streamed tool call, joined to its siblings by ``index``."""

    index: int
    id: str | None = None
    name: str | None = None
    arguments: str | None = None


@dataclass(frozen=True)
class WireChunk:
    """One stream frame.

    ``usage`` is ``None`` when the frame carried no usage at all; a frame that
    carried a usage object reports it even when every count is missing.
    ``service_tier`` is the served tier the frame reported, if any; the stream
    transports keep the last one any frame reported.
    """

    text: str | None = None
    tool_fragments: tuple[WireToolFragment, ...] = ()
    finish_reason: str | None = None
    native_finish_reason: str | None = None
    usage: WireUsage | None = None
    cost: float | None = None
    service_tier: str | None = None


@dataclass(frozen=True)
class WireStreamEnd:
    """What the stream reported as a whole once its frames ran out.

    The last item a wire stream yields. A provider stream can expose usage and
    cost on the stream object itself rather than on any frame; the transports
    fall back to these values.
    """

    usage: WireUsage = field(default_factory=WireUsage)
    cost: float | None = None


@dataclass(frozen=True)
class CallContext:
    """Who is asking, and for what, on one provider round trip.

    Built by each transport from what the call layer passed it, and never
    sent to LiteLLM. It is the source of the public request a test fake
    receives, so it holds no credentials or provider-native kwargs.
    ``feature``, ``label``, ``call_id`` and ``attempt`` are ``None`` when a
    transport is called directly, without the call layer's identity.
    ``service_tier`` is the tier the call asked for, as the host wrote it, not
    the provider's translation of it.
    """

    kind: CallKind
    prompt: str | Sequence[ChatMessage]
    messages: Sequence[ChatMessage]
    model: str
    provider: str
    temperature: float | None
    max_tokens: int | None
    reasoning_effort: ReasoningEffort | None
    service_tier: str | None = None
    feature: str | None = None
    label: str | None = None
    call_id: str | None = None
    attempt: int | None = None
    output_schema: type[BaseModel] | None = None
    tools: Sequence[ToolDefinition] = ()
    tool_choice: ToolChoice | None = None
    repair: bool = False
    timeout: float | None = None


@dataclass(frozen=True)
class WireRequest:
    """One provider round trip.

    ``kwargs`` is the complete request as LiteLLM receives it: model, messages,
    tools, sampling settings and the provider's credential and native kwargs.
    ``call`` is the request's identity and inputs, for an installed double.
    """

    kwargs: dict[str, object]
    call: CallContext | None = None
    requests: list[RequestSnapshot] | None = None


@dataclass(frozen=True)
class DecisionContext:
    """Who is asking, and what, on one decision round trip.

    The decision counterpart of :class:`CallContext`, and like it never sent
    to LiteLLM and free of credentials. ``questions`` maps each question's
    name to the question, in the caller's order; ``model`` is the
    provider-routed id.
    """

    input: str
    questions: Mapping[str, DecisionQuestion]
    model: str
    provider: str
    timeout: float | None = None
    feature: str | None = None
    label: str | None = None
    call_id: str | None = None
    attempt: int | None = None
    kind: CallKind = "decision"


@dataclass(frozen=True)
class WireRefusal:
    """A question the provider did not answer, as LiteLLM's refusal answer reports it."""


@dataclass(frozen=True)
class WireDecision:
    """One decision response.

    ``answers`` holds an entry for every question asked, keyed by name in the
    request's order: an answer, or a :class:`WireRefusal`.
    """

    answers: Mapping[str, DecisionAnswer | WireRefusal]
    usage: WireUsage = field(default_factory=WireUsage)
    cost: float | None = None


class TransportDouble(Protocol):
    """A stand-in for the provider round trip, installed by :mod:`llmkit.testing`.

    The transports consult it inside the rate-limiter slot, so whatever it
    returns or raises passes through the same limiter outcome, circuit breaker
    and retry handling as a real provider's answer.

    A double may also answer decision calls through an optional
    ``async def decide(self, call: DecisionContext) -> WireDecision`` method.
    It is not part of this protocol, so a double written before decision
    calls existed still satisfies it; a decision call made while a double
    without ``decide`` is installed fails with a ``TypeError`` naming it.
    """

    async def respond(self, call: CallContext) -> WireResponse:
        """Answer one buffered round trip."""
        ...

    def stream(self, call: CallContext) -> AsyncIterator[WireChunk | WireStreamEnd]:
        """Answer one streamed round trip, ending with a :class:`WireStreamEnd`."""
        ...


# The installed doubles, innermost last. One process-wide slot by design: a
# ContextVar would miss threads the host starts itself, such as a web server
# under test. The lock guards the list against installs from several threads.
_doubles: list[TransportDouble] = []
_doubles_lock = threading.Lock()


def _reset_after_fork() -> None:
    """Give a forked child an unheld doubles lock; installed doubles stay.

    Runs in the child between ``fork`` and its first line of code, so it takes
    no lock, logs nothing and cannot raise.
    """
    global _doubles_lock
    _doubles_lock = threading.Lock()


# Registered once, at import. Each llmkit subsystem registers its own child-side
# hook; none reads state another writes, so their order does not matter.
if sys.platform != "win32":
    os.register_at_fork(after_in_child=_reset_after_fork)


def push_double(double: TransportDouble) -> None:
    """Install *double* as the active one, above any already installed."""
    with _doubles_lock:
        _doubles.append(double)


def remove_double(double: TransportDouble) -> None:
    """Uninstall *double*, wherever it sits; a no-op when it is not installed."""
    with _doubles_lock:
        for position in range(len(_doubles) - 1, -1, -1):
            if _doubles[position] is double:
                del _doubles[position]
                return


def active_double() -> TransportDouble | None:
    """The most recently installed double still in place, or ``None``."""
    with _doubles_lock:
        return _doubles[-1] if _doubles else None
