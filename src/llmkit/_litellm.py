"""Internal LiteLLM call layer.

The single place that talks to LiteLLM (and, for structured output,
``instructor`` over LiteLLM). The public call functions in
:mod:`llmkit.calls` build/log :class:`LLMCallRecord`s
around these helpers; this module owns provider routing, the rate-limit
semaphore, structured-output mode pinning, and best-effort cost extraction.

**The transport boundary.** Every provider round trip crosses :func:`_send`
(buffered) or :func:`_stream` (streamed), inside the rate-limiter slot, as
llmkit's own types from :mod:`llmkit._transport`. Behind the boundary,
:func:`_acompletion` is the LiteLLM adapter, and the ``_wire_*`` readers are
the only code that reads LiteLLM's response objects; everything after them
reads wire types. A fake installed through :mod:`llmkit.testing` answers at
the boundary instead, so the limiter, breaker, retry and parsing still run.
That is the supported way for downstream code to fake a provider; patching
this module is not.

**Internal test seams.** The library's own tests patch three levels here,
and they stay internal: the five transport coroutines
(``acompletion_structured`` / ``acompletion_text`` / ``acompletion_tools`` /
``astream_text`` / ``astream_tools``), :func:`_acompletion`, and
``litellm.acompletion`` itself. A test belongs on these seams when it tests
the LiteLLM adapter itself, needs input the public fake cannot produce (a
LiteLLM-shaped response, a mid-stream failure), or deliberately isolates the
call layer from the limiter and breaker. A test of behavior observable
through the public call functions, whose inputs the public fake can express,
belongs on :mod:`llmkit.testing`.

**Every reach into this module is a *function-local* ``import
llmkit._litellm as _litellm``** (the call modules under :mod:`llmkit.calls`
and :mod:`llmkit.sync`), never a module-level import. That is not style: this
module imports ``litellm`` eagerly at line scope below, and ``import llmkit``
must leave litellm out of ``sys.modules`` entirely — a multi-second import a
local-first library consumed by CLIs should not pay until the first provider
call. ``tests/packaging/test_litellm_lazy_import.py`` pins that contract in a
fresh interpreter. Binding the *module object* (rather than
``from llmkit._litellm import acompletion_structured``) is what additionally
keeps the patch seam live: the attribute lookup resolves at call time, so a
patch installed after import is seen. The absolute ``import llmkit._litellm``
form is deliberate too — ``from llmkit import _litellm`` would route through
the package ``__init__`` and reintroduce the static import cycle that used to
force a file-level ``reportImportCycles`` waiver there.

LiteLLM's ``acompletion`` and instructor's ``create_with_completion`` carry
very strict, heavily-overloaded type stubs that reject this module's generic
``**credential-kwargs`` and ``list[Message]`` message shapes. Those
call expressions therefore carry a single ``reportArgumentType`` suppression
each, tagged ``raw-llm`` — the boundary where our thin wrapper meets the
provider SDK's exhaustive parameter surface.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import sys
import threading
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Mapping,
    Sequence,
)
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Literal, cast

import instructor
import litellm
from instructor.core.exceptions import (
    IncompleteOutputException,
    InstructorRetryException,
    ResponseParsingError,
)
from instructor.core.hooks import Hooks
from litellm import CustomStreamWrapper
from litellm.exceptions import BadRequestError, NotFoundError
from litellm.types.utils import Delta, ModelResponse, ModelResponseStream, StreamingChoices, Usage
from pydantic import BaseModel, ValidationError
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt

from llmkit._diagnostics import report
from llmkit._durations import duration
from llmkit._messages import resolve_reasoning_effort, wire_messages
from llmkit._snapshot import snapshot_data
from llmkit._transport import (
    CallContext,
    CallKind,
    DecisionContext,
    ServiceTiers,
    WireChunk,
    WireDecision,
    WireFunction,
    WireRefusal,
    WireRequest,
    WireResponse,
    WireStreamEnd,
    WireToolCall,
    WireToolFragment,
    WireUsage,
    active_double,
)
from llmkit._types import ChatMessage, ReasoningEffort, ServiceTierRequest
from llmkit.decisions import (
    ChoiceAnswer,
    ChoiceProbability,
    DecisionAnswer,
    DecisionQuestion,
    PredicateAnswer,
    ScoreAnswer,
    ScoreProbability,
    answer_matches,
    question_data,
)
from llmkit.exceptions import (
    REPAIRABLE_PARSE_ERRORS,
    ContentFilterError,
    FinishReasonError,
    OutputLimitDiagnostics,
    OutputLimitError,
    ProviderFailureError,
    StructuredOutputError,
    UnsupportedSchemaError,
    normalize_transient_provider_error,
    underlying_provider_error,
    validation_failure_summary,
)
from llmkit.logging.record import OutcomeErrorItem, RequestOutcome, RequestSnapshot
from llmkit.options import DEFAULT_SCHEMA_REPAIRS
from llmkit.providers import LLMProviderInterface, build_provider
from llmkit.rate_limiting import GlobalRateLimiter
from llmkit.tools import ToolChoice, ToolDefinition, ToolName, guard_tool_choice

logger = logging.getLogger(__name__)


class _NotSent:
    """Sentinel type: no transport call in this context has returned yet."""


_NOT_SENT = _NotSent()

# The temperature the funnel actually sent on its last *successful* call in
# this context: the caller's value, or ``None`` when the model refused it and
# the request was re-issued without it. The same three-party protocol as the
# queue-wait stamp (:mod:`llmkit.rate_limiting._observability`): the call
# layer calls :func:`begin_sent_temperature` before each transport await,
# :func:`_acompletion` stamps on return, and the call layer copies
# :func:`sent_temperature` into a plain local *immediately* after the await —
# never at record-build time, because a streaming record may be written from
# another task's context (see ``llmkit.calls.stream``).
_sent_temperature: ContextVar[float | None | _NotSent] = ContextVar(
    "_llmkit_sent_temperature", default=_NOT_SENT
)

_TEMPERATURE = "temperature"
_DROP_PARAMS = "additional_drop_params"
# LiteLLM's per-call opt-out of its proxy MCP gateway check; see _acompletion.
_SKIP_MCP_HANDLER = "_skip_mcp_handler"
# The routing step OpenRouter names when ``require_parameters`` left no endpoint.
_OPENROUTER_PARAMETER_FILTER = "Filter by Parameters"


def begin_sent_temperature() -> None:
    """Clear the sent-temperature stamp before an attempt reaches the transport.

    Without the reset an attempt that raised, or a test double that never
    reached :func:`_acompletion`, would inherit an earlier call's stamp.
    """
    _ = _sent_temperature.set(_NOT_SENT)


# The current attempt's service-tier holder. The call layer installs a fresh
# :class:`ServiceTiers` with :func:`begin_service_tiers` where it calls
# :func:`begin_sent_temperature`, and keeps the returned instance as a plain
# local. Each adapter looks the holder up exactly once, right after merging
# the request arguments (before any await or yield), and writes into that
# instance from then on; it never re-reads the variable, so a stream whose
# consumer runs its own llmkit calls between chunks cannot write into theirs.
_service_tiers: ContextVar[ServiceTiers | None] = ContextVar("_llmkit_service_tiers", default=None)


def begin_service_tiers() -> ServiceTiers:
    """Install and return a fresh service-tier holder for the attempt about to run."""
    tiers = ServiceTiers()
    _ = _service_tiers.set(tiers)
    return tiers


def _attempt_service_tiers(service_tier: ServiceTierRequest | None) -> ServiceTiers:
    """The attempt's holder, with the requested tier as the host wrote it.

    The requested tier comes from the resolved setting, not from the built
    request, which may carry a translation of it (``standard_only``,
    ``speed``). Falls back to a detached holder when no call layer began one
    (a direct transport caller), so the adapters never branch on it.
    """
    tiers = _service_tiers.get()
    if tiers is None:
        tiers = ServiceTiers()
    tiers.requested = service_tier.tier if service_tier is not None else None
    return tiers


def sent_temperature(requested: float | None) -> float | None:
    """The temperature the last transport call in this context sent.

    Falls back to *requested* when nothing stamped since
    :func:`begin_sent_temperature`: the attempt raised, or a patched transport
    bypassed the funnel.
    """
    sent = _sent_temperature.get()
    return requested if isinstance(sent, _NotSent) else sent


def _refuses_temperature(exc: Exception, kwargs: dict[str, object]) -> bool:
    """Whether *exc* refuses the ``temperature`` this request carried.

    Two shapes count. A 400 naming ``temperature`` covers LiteLLM's client-side
    ``UnsupportedParamsError`` (a ``BadRequestError`` subclass) and a
    provider's own 400 alike, so the behaviour does not depend on which LiteLLM
    model map loaded. OpenRouter's parameter-filter 404 is the other: every
    OpenRouter request carries ``provider.require_parameters``, so a model with
    no endpoint accepting a temperature answers ``No endpoints found that can
    handle the requested parameters``, with routing failed at its ``Filter by
    Parameters`` step. That body names no parameter, so when some other
    parameter was the one filtered, the re-issue meets the same 404 and the
    original is raised. OpenRouter's retired-model 404 (``No endpoints found for
    <model>``) carries no such marker and never matches. A request that already
    asks LiteLLM to drop ``temperature`` is never re-issued.
    """
    if _TEMPERATURE not in kwargs:
        return False
    already_dropped = kwargs.get(_DROP_PARAMS)
    if isinstance(already_dropped, list) and _TEMPERATURE in cast("list[object]", already_dropped):
        return False
    status = getattr(exc, "status_code", None)
    if isinstance(exc, BadRequestError):
        return status == 400 and _TEMPERATURE in str(exc).lower()
    if isinstance(exc, NotFoundError):
        return (
            status == 404
            and getattr(exc, "llm_provider", None) == "openrouter"
            and _OPENROUTER_PARAMETER_FILTER in str(exc)
        )
    return False


# Models whose refused temperature has already been reported at WARNING. A
# refusal is a fact about the model, not about one call, so one warning per
# model is enough; every later drop logs at DEBUG. The lock makes the
# check-and-add atomic across the sync bridge's loop and host loops alike.
_temperature_warned_models: set[str] = set()
_temperature_warned_lock = threading.Lock()


def _reset_after_fork() -> None:
    """Give a forked child an unheld temperature-warning lock.

    Runs in the child between ``fork`` and its first line of code, so it takes
    no lock, logs nothing and cannot raise. LiteLLM's logging worker is
    detached by :mod:`llmkit.sync`'s hook, which is registered whether or not
    this module was ever imported.
    """
    global _temperature_warned_lock
    _temperature_warned_lock = threading.Lock()


# Registered once, at import. Each llmkit subsystem registers its own child-side
# hook; none reads state another writes, so their order does not matter.
if sys.platform != "win32":
    os.register_at_fork(after_in_child=_reset_after_fork)


def _report_dropped_temperature(model: object, value: object) -> None:
    """Tell the caller their ``temperature`` was dropped for *model*.

    The caller's choice was overridden by a correctness decision, so it must
    be visible rather than surface only as ``temperature: None`` in a record.
    """
    name = str(model)
    with _temperature_warned_lock:
        first = name not in _temperature_warned_models
        _temperature_warned_models.add(name)
    level = logging.WARNING if first else logging.DEBUG
    _ = report(
        logger,
        level,
        "%s refused temperature=%r, so llmkit re-sent the request without it; "
        + "the provider's own default applied. Stop passing temperature for this "
        + "model to silence this.",
        name,
        value,
    )


def reset_temperature_warnings() -> None:
    """Forget which models were warned about; for the test support package."""
    with _temperature_warned_lock:
        _temperature_warned_models.clear()


def _without_temperature(kwargs: dict[str, object]) -> dict[str, object]:
    """*kwargs* plus LiteLLM's per-call ``additional_drop_params=["temperature"]``.

    The ``temperature`` key itself stays, so the re-issued request differs from
    the refused one only in the parameter it named; a host-supplied drop list
    is extended, not replaced.
    """
    existing = kwargs.get(_DROP_PARAMS)
    drop: list[object] = list(cast("list[object]", existing)) if isinstance(existing, list) else []
    return {**kwargs, _DROP_PARAMS: [*drop, _TEMPERATURE]}


def _deadline(kwargs: dict[str, object]) -> float | None:
    """The request's effective ``timeout`` in seconds, or ``None`` for no deadline.

    Read from the request as LiteLLM receives it, not from the call's own
    option, because a provider's ``completion_kwargs`` can carry a timeout the
    call did not set, and that is the value the request is sent with. A value
    that is not a number (an ``httpx.Timeout``, say) is LiteLLM's alone to
    apply; llmkit enforces only seconds. Numeric values must be finite and
    nonnegative; bools and invalid numbers raise ``ValueError``.
    """
    value = kwargs.get("timeout")
    if not isinstance(value, (int, float)):
        return None
    return float(duration(value, "timeout"))


async def _within[T](timeout: float | None, awaitable: Awaitable[T]) -> T:
    """Await *awaitable*, cut off after *timeout* seconds with a ``TimeoutError``.

    The per-round-trip deadline llmkit enforces itself. LiteLLM's own timeout
    is an HTTP read timeout that a provider keeping the connection alive
    without answering never trips, and on the OpenAI-compatible routes the SDK
    retries a timed-out request inside one call, so it cannot bound an
    attempt. This scope can: whatever the request is waiting on is cancelled at
    the deadline. ``0.0`` is accepted and fires at the first suspension.

    The ``TimeoutError`` ``asyncio.timeout`` raises carries no message, which
    would log as ``"TimeoutError: "``; this one names the deadline. A
    ``TimeoutError`` the awaited code raised itself, before the deadline,
    passes through unchanged. The scope never spans a ``yield``: a sync
    stream runs each step in its own task, and a scope entered in one task
    cannot be exited in another.
    """
    if timeout is None:
        return await awaitable
    scope = asyncio.timeout(timeout)
    try:
        async with scope:
            return await awaitable
    except TimeoutError:
        if scope.expired():
            raise TimeoutError(f"no provider response within {timeout:g}s") from None
        raise


class _Exhausted:
    """Sentinel type: a bounded frame source has run out."""


_EXHAUSTED = _Exhausted()


async def _bounded_frames[T](source: AsyncIterator[T], timeout: float | None) -> AsyncGenerator[T]:
    """Each item of *source*, every wait for the next one bounded by *timeout*.

    One deadline per frame, entered and left before the frame is yielded, so
    no scope is held across the consumer's suspension. *source* is closed on
    the way out, however that happens: a stream cut at its deadline would
    otherwise keep the stalled response open until garbage collection.
    """
    try:
        while True:
            item = await _within(timeout, anext(source, _EXHAUSTED))
            if isinstance(item, _Exhausted):
                return
            yield item
    finally:
        aclose = cast("Callable[[], Awaitable[object]] | None", getattr(source, "aclose", None))
        if aclose is not None:
            _ = await aclose()


_RECORDED_SETTINGS = (
    "model",
    "stream",
    "temperature",
    "max_tokens",
    "reasoning_effort",
    "timeout",
    "tool_choice",
    "response_format",
    "additional_drop_params",
)


def _transport_owned(key: str, value: object) -> bool:
    """Whether a request value is LiteLLM's alone, so neither copied nor recorded.

    A provider's ``completion_kwargs`` may supply a non-numeric ``timeout``
    (an ``httpx.Timeout``, say; see :func:`_deadline`). It is an opaque
    behavioral object like a client: dispatch borrows it and request history
    omits it, rather than failing the plain-data snapshot.
    """
    return key == "timeout" and value is not None and not isinstance(value, (int, float))


def _recorded_settings(kwargs: dict[str, object]) -> dict[str, object]:
    settings = {
        key: kwargs[key]
        for key in _RECORDED_SETTINGS
        if key in kwargs and not _transport_owned(key, kwargs[key])
    }

    # Provider kwargs are borrowed by dispatch. Read only plain data at
    # approved paths, without copying or traversing arbitrary siblings.
    def fields(value: object) -> dict[str, object]:
        return cast("dict[str, object]", value) if type(value) is dict else {}

    parallel = kwargs.get("parallel_tool_calls")
    if isinstance(parallel, bool):
        settings["parallel_tool_calls"] = parallel
    for key in ("service_tier", "speed"):
        value = kwargs.get(key)
        if type(value) is str:
            settings[key] = value

    body = fields(kwargs.get("extra_body"))
    routing = fields(body.get("provider")).get("require_parameters")
    effort = fields(body.get("reasoning")).get("effort")
    recorded_body: dict[str, object] = {}
    if isinstance(routing, bool):
        recorded_body["provider"] = {"require_parameters": routing}
    if type(effort) is str:
        recorded_body["reasoning"] = {"effort": effort}
    if recorded_body:
        settings["extra_body"] = recorded_body

    usage = fields(kwargs.get("stream_options")).get("include_usage")
    if isinstance(usage, bool):
        settings["stream_options"] = {"include_usage": usage}
    return settings


def _record_request(
    requests: list[RequestSnapshot] | None,
    kwargs: dict[str, object],
    *,
    repair: bool,
) -> None:
    """Record the prepared dispatch before handing mutable data to transport.

    The allowlist includes parallel_tool_calls, service_tier and speed. Only
    extra_body.provider.require_parameters, extra_body.reasoning.effort and
    stream_options.include_usage survive from those nested objects. Credentials
    and arbitrary provider kwargs never enter history. It belongs to one outer
    attempt and is passed explicitly, including across streamed yields.
    """
    if requests is None:
        return
    requests.append(
        snapshot_data(
            RequestSnapshot(
                messages=cast("list[dict[str, object]]", kwargs.get("messages", [])),
                tools=cast("list[dict[str, object]]", kwargs.get("tools", [])),
                repair=repair,
                settings=_recorded_settings(kwargs),
            ),
            "request",
        )
    )


def _dispatch_data(kwargs: dict[str, object]) -> dict[str, object]:
    """Give each SDK invocation its own data, including in-call reissues.

    A transport can normalize messages or schemas in place. Those edits must
    not reach Instructor's repair input or a temperature fallback. Behavioral
    provider kwargs (clients, credentials and so on) remain borrowed.
    """
    return {
        key: snapshot_data(value, f"request.{key}")
        if key in (*_RECORDED_SETTINGS, "messages", "tools") and not _transport_owned(key, value)
        else value
        for key, value in kwargs.items()
    }


async def _acompletion(
    *, _requests: list[RequestSnapshot] | None = None, _repair: bool = False, **kwargs: object
) -> ModelResponse | CustomStreamWrapper:
    """Typed boundary over ``litellm.acompletion``.

    LiteLLM's shipped stub types ``acompletion`` with ``Unknown`` in several
    parameter slots (``messages``/``stop``/``model_list`` …) and exposes the
    attribute itself with a partially-unknown type, which would otherwise leak
    ``reportUnknownMemberType`` into every call site. Funnelling the call
    through here narrows that member access (and the result) in one place to the
    single fact callers rely on: it resolves to a ``ModelResponse`` (or, with
    ``stream=True``, a ``CustomStreamWrapper``).

    ``litellm.acompletion`` is resolved *inside* the call so unit tests can keep
    patching ``llmkit._litellm.litellm.acompletion`` to stub the provider; the
    per-call ``reportArgumentType`` suppressions at each caller cover the
    over-strict argument shapes (credential splat, message-list typing).

    This is also the boundary where a litellm-native 503 is re-owned: litellm's
    ``ServiceUnavailableError`` matches the transport tuple only via a metaclass
    ``isinstance`` hook that ``except`` clauses bypass, so left raw it would slip
    through a host's documented ``except LLM_RECOVERABLE_ERRORS`` net. It is
    re-raised as :class:`llmkit.exceptions.ServiceUnavailableError` (original on
    ``__cause__``). Uncovered provider API errors with mapped 500/502/529 become
    :class:`llmkit.exceptions.TransientProviderError`; other errors retain their
    identity. The shared normalizer decides which caught errors change.

    It is also where a refused ``temperature`` is omitted. When LiteLLM
    (client-side), the provider (an HTTP 400), or OpenRouter (a 404 from its
    parameter filter, see :func:`_refuses_temperature`) refuses the request's
    ``temperature`` as unsupported for the model, the same request is re-issued
    exactly once with LiteLLM's per-call ``additional_drop_params`` naming it —
    never the process-global ``litellm.drop_params``. If the re-issue fails too,
    the *original* refusal is raised, the second error chained as its context.
    The temperature actually sent is stamped for the call record (see
    :func:`sent_temperature`), and the drop is logged: at WARNING the first
    time a model refuses, naming the model and the dropped value, and at
    DEBUG after that. A host that sets the global
    ``litellm.drop_params`` makes LiteLLM drop silently instead, so no refusal
    reaches here and the record shows the caller's value.

    It is also where a request carrying ``tools`` opts out of LiteLLM's proxy
    MCP gateway, with LiteLLM's per-call ``_skip_mcp_handler=True``. Unless that
    switch is set, ``completion`` enters a check that asks whether any tool names
    the gateway, and in LiteLLM 1.106.0 through 1.108.3 the check's module
    imports the ``mcp`` package at module level. ``mcp`` ships only in LiteLLM's
    ``mcp``/``proxy`` extras, so on a plain install every tool call failed
    before anything was sent, as an ``APIConnectionError`` reading
    ``No module named 'mcp'`` (BerriAI/litellm#46045, fixed by #45961 and first
    released in 1.108.4). Skipping is safe because llmkit builds only
    ``{"type": "function", ...}`` tools, which that check classifies as non-MCP
    anyway. ``completion`` pops the key before parameter mapping, so it never
    reaches a provider, and it is set on these *kwargs* so the temperature
    re-issue carries it too. Why llmkit does this rather than cap LiteLLM or
    require the ``mcp`` extra is recorded on the ``litellm`` requirement in
    ``pyproject.toml``.

    It is also where the request's ``timeout`` becomes a deadline llmkit
    enforces (see :func:`_within`). Each send gets its own: the
    refused-temperature re-issue is a second round trip with a fresh budget,
    as is instructor's schema-repair re-ask, which reaches here as a second
    call. For a stream the deadline bounds opening it; :func:`_stream` bounds
    each frame after that.
    """
    timeout = _deadline(kwargs)
    acompletion = cast(
        "Callable[..., Coroutine[object, object, ModelResponse | CustomStreamWrapper]]",
        litellm.acompletion,
    )
    if kwargs.get("tools"):
        _ = kwargs.setdefault(_SKIP_MCP_HANDLER, True)
    try:
        try:
            _record_request(_requests, kwargs, repair=_repair)
            result = await _within(timeout, acompletion(**_dispatch_data(kwargs)))
        except Exception as refused:
            if not _refuses_temperature(refused, kwargs):
                raise
            try:
                fallback = _without_temperature(kwargs)
                _record_request(_requests, fallback, repair=_repair)
                result = await _within(timeout, acompletion(**_dispatch_data(fallback)))
            except Exception:
                # Raised inside this handler, so the second error rides on
                # ``__context__`` while the caller sees the refusal it caused.
                raise refused  # noqa: B904 — the original is the error to surface
            _ = _sent_temperature.set(None)
            _report_dropped_temperature(kwargs.get("model"), kwargs.get(_TEMPERATURE))
            return result
        sent = kwargs.get(_TEMPERATURE)
        _ = _sent_temperature.set(sent if isinstance(sent, (int, float)) else None)
        return result
    except Exception as e:
        normalized = normalize_transient_provider_error(e)
        if normalized is not e:
            raise normalized from e
        raise


async def _send(request: WireRequest) -> WireResponse:
    """One buffered provider round trip, as llmkit's own response type.

    The boundary the buffered transports await, always inside the
    rate-limiter slot. A double installed through :mod:`llmkit.testing`
    answers here in place of the provider; otherwise the LiteLLM adapter does:
    :func:`_acompletion`, whose duties (transient-error normalization, the
    temperature re-issue and stamp, the MCP-handler opt-out, the deadline) this only wraps
    with a conversion. The double answers under the same deadline, so a
    ``Reply(delay=...)`` longer than the request's ``timeout`` times out.
    """
    double = active_double()
    if double is not None and request.call is not None:
        _record_request(request.requests, request.kwargs, repair=request.call.repair)
        return await _within(_deadline(request.kwargs), double.respond(request.call))
    return _wire_response(
        await _acompletion(
            _requests=request.requests,
            _repair=request.call.repair if request.call is not None else False,
            **request.kwargs,
        ),
        speed_sent=_FAST_MODE_KEY in request.kwargs,
    )


async def _stream(request: WireRequest) -> AsyncGenerator[WireChunk | WireStreamEnd]:
    """One streamed provider round trip: wire chunks, then one :class:`WireStreamEnd`.

    A transient API error can surface mid-iteration, because the wrapper fetches
    chunks lazily after :func:`_acompletion` has returned. It is re-owned exactly as the
    call-time boundary does, so the stream path keeps the
    ``except LLM_RECOVERABLE_ERRORS`` contract too.

    The request's ``timeout`` bounds opening the stream (in
    :func:`_acompletion`) and then each wait for the next wire frame, the
    first one included, but never the stream's whole duration and never the
    consumer's time between frames. A breach raises ``TimeoutError``. Whether
    that is retried is the retry loop's decision, made on whether its
    consumer has received anything yet. The double streams under the same
    deadlines.
    """
    timeout = _deadline(request.kwargs)
    double = active_double()
    if double is not None and request.call is not None:
        _record_request(request.requests, request.kwargs, repair=request.call.repair)
        async with aclosing(_bounded_frames(aiter(double.stream(request.call)), timeout)) as frames:
            async for item in frames:
                yield item
        return
    # stream=True makes acompletion return a CustomStreamWrapper, whose async
    # iteration yields typed ModelResponseStream chunks.
    stream = cast(
        "CustomStreamWrapper",
        await _acompletion(
            _requests=request.requests,
            _repair=request.call.repair if request.call is not None else False,
            **request.kwargs,
        ),
    )
    speed_sent = _FAST_MODE_KEY in request.kwargs
    usage: object = None
    try:
        async with aclosing(_bounded_frames(aiter(stream), timeout)) as chunks:
            async for chunk in chunks:
                frame_usage: object = getattr(chunk, "usage", None)
                if frame_usage is not None:
                    usage = frame_usage
                yield _wire_chunk(chunk, speed_sent=speed_sent)
    except Exception as e:
        normalized = normalize_transient_provider_error(e)
        if normalized is not e:
            raise normalized from e
        raise
    # Older supported LiteLLM versions leave response_cost at a 0.0 placeholder.
    # Upstream PR #55723 fixes exhausted streams, but our floor predates it:
    # https://github.com/BerriAI/litellm/pull/55723
    # Keep raw usage so cached-prompt details reach its calculator.
    if usage is None:
        usage = getattr(stream, "usage", None)
    yield WireStreamEnd(
        usage=_wire_usage(stream), cost=_stream_cost(usage, request.kwargs.get("model"))
    )


def _stream_cost(usage: object, model: object) -> float | None:
    """Best-effort pricing from provider counts, using LiteLLM's own table."""
    reported = getattr(usage, "cost", None)
    if isinstance(reported, (int, float)) and not isinstance(reported, bool):
        return float(reported)
    if usage is None or not isinstance(model, str):
        return None
    try:
        response = ModelResponse(model=model, usage=usage)
        cost = litellm.completion_cost(completion_response=response, model=model)
        # Nonlocal zero entries may be placeholders, not evidence of a free call.
        return cost if cost != 0 or model.startswith("ollama_chat/") else None
    except Exception:
        _ = report(
            logger, logging.DEBUG, "Could not price streamed response for %s", model, exc_info=True
        )
        return None


def _cache_count(*values: object) -> int | None:
    """First valid normalized cache count; zero is reported, not a fallback."""
    return next((value for value in values if type(value) is int and value >= 0), None)


def _wire_usage(raw: object) -> WireUsage:
    """Read *raw*'s ``usage`` into :class:`WireUsage`, pure ``getattr``.

    Any missing or non-``int`` count is ``None``; nothing here raises.
    """
    usage = getattr(raw, "usage", None)
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    total = getattr(usage, "total_tokens", None)
    reasoning = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None)
    details = getattr(usage, "prompt_tokens_details", None)
    cache_write = _cache_count(
        getattr(details, "cache_write_tokens", None),
        getattr(details, "cache_creation_tokens", None),
        getattr(usage, "cache_creation_input_tokens", None),
    )
    cached_read = _cache_count(
        getattr(details, "cached_tokens", None),
        getattr(usage, "cache_read_input_tokens", None),
    )
    # Instructor's supported versions differ in which detail fields they sum.
    # Our immutable snapshot follows the same returned completions, independently
    # of its mutation of the ordinary usage totals. Only our renderer sets it.
    hidden: object = getattr(raw, "_hidden_params", None)
    accumulated = (
        cast("dict[str, object]", hidden).get("llmkit_cache_usage")
        if isinstance(hidden, dict)
        else None
    )
    if isinstance(accumulated, WireUsage):
        cache_write = accumulated.cache_write_tokens
        cached_read = accumulated.cached_read_tokens
    return WireUsage(
        prompt_tokens=prompt if isinstance(prompt, int) else None,
        completion_tokens=completion if isinstance(completion, int) else None,
        total_tokens=total if isinstance(total, int) else None,
        reasoning_tokens=reasoning if isinstance(reasoning, int) else None,
        cache_write_tokens=cache_write,
        cached_read_tokens=cached_read,
    )


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _wire_tool_call(raw: object) -> WireToolCall:
    """One LiteLLM tool call; a field that is not a ``str`` becomes ``None``.

    The parser rejects a non-``str`` field as a malformed call either way, so
    narrowing here changes no outcome.
    """
    function = getattr(raw, "function", None)
    return WireToolCall(
        id=_str_or_none(getattr(raw, "id", None)),
        function=WireFunction(
            name=_str_or_none(getattr(function, "name", None)),
            arguments=_str_or_none(getattr(function, "arguments", None)),
        ),
    )


def _native_finish_reason(choice: object) -> str | None:
    fields = getattr(choice, "provider_specific_fields", None)
    if isinstance(fields, Mapping):
        return _str_or_none(cast("Mapping[object, object]", fields).get("native_finish_reason"))
    return None


#: The request argument Anthropic's fast mode is asked for with. When a request
#: carried it, the speed the response's usage reports is the served value.
_FAST_MODE_KEY = "speed"


def _served_service_tier(raw: object, *, speed_sent: bool = False) -> str | None:
    """The service tier *raw* reports serving, verbatim, or ``None``.

    When the request asked for Anthropic's fast mode (*speed_sent*), the speed
    the usage block reports (``fast`` or ``standard``) comes first: that is
    what the host's ``"priority"`` asked for, and the same response also
    reports Anthropic's capacity tier (``standard``), which does not say
    whether fast mode was served. The value is not mapped back to
    ``priority``.

    The three places LiteLLM itself consults, in its order: the top-level
    ``service_tier`` (a pydantic extra on ``ModelResponse`` and
    ``ModelResponseStream``, not a declared field), the usage block's
    ``service_tier``, then ``_hidden_params["provider_specific_fields"]
    ["traffic_type"]``, where LiteLLM's Gemini transform keeps Google's
    ``trafficType``. The first non-empty string wins and llmkit maps nothing.
    From LiteLLM 1.112.0 LiteLLM itself maps a Vertex ``trafficType`` to a
    top-level ``service_tier`` (``default``, ``priority`` or ``flex``), which
    comes first; below it Google's raw ``ON_DEMAND`` and the like reach the
    record unmapped. Total ``getattr``: nothing here raises.
    """
    usage = getattr(raw, "usage", None)
    candidates: list[object] = [getattr(usage, _FAST_MODE_KEY, None)] if speed_sent else []
    candidates += [
        getattr(raw, "service_tier", None),
        getattr(usage, "service_tier", None),
    ]
    hidden = getattr(raw, "_hidden_params", None)
    if isinstance(hidden, Mapping):
        fields = cast("Mapping[object, object]", hidden).get("provider_specific_fields")
        if isinstance(fields, Mapping):
            candidates.append(cast("Mapping[object, object]", fields).get("traffic_type"))
    for candidate in candidates:
        if isinstance(candidate, str) and candidate:
            return candidate
    return None


def _reports_counts(usage: WireUsage) -> bool:
    """Whether *usage* carries any token count (cache counts aside)."""
    return any(count is not None for count in (*usage.counts(), usage.reasoning_tokens))


def _attempt_usage(raw: object, fallback: WireUsage | None = None) -> WireUsage:
    """A structured attempt's in-call usage total, read from *raw*.

    instructor's tally rewrites ``usage`` on the last rendered completion to
    its in-call total, which is preferred (the success and validation paths
    have always read it). It rewrites only a completion that reported counts,
    so when the last send reported none, the total :func:`_render_model_response`
    stamped is read instead, then *fallback*: earlier sends were still paid for.
    """
    usage = _wire_usage(raw)
    if _reports_counts(usage):
        return usage
    hidden: object = getattr(raw, "_hidden_params", None)
    stamped = (
        cast("dict[str, object]", hidden).get("llmkit_usage_total")
        if isinstance(hidden, dict)
        else None
    )
    if isinstance(stamped, WireUsage) and _reports_counts(stamped):
        return stamped
    if fallback is not None and _reports_counts(fallback):
        return fallback
    return usage


def _wire_response(raw: object, *, speed_sent: bool = False) -> WireResponse:
    """Convert a LiteLLM completion to :class:`WireResponse`.

    Total ``getattr`` rather than typed, so a test double shaped like a
    completion (a ``SimpleNamespace``, a ``MagicMock``) converts as a real
    ``ModelResponse`` does. Message content becomes ``None`` only when absent;
    anything else is coerced by :func:`_coerce_text_content`.
    """
    usage = _wire_usage(raw)
    cost = _response_cost(raw)
    service_tier = _served_service_tier(raw, speed_sent=speed_sent)
    choices = cast("object", getattr(raw, "choices", None))
    if not choices:
        # A degenerate empty-``choices`` response (e.g. a malformed
        # OpenAI-compatible proxy returning ``{"choices": []}``).
        return WireResponse(has_choice=False, usage=usage, cost=cost, service_tier=service_tier)
    choice = cast("Sequence[object]", choices)[0]
    message = getattr(choice, "message", None)
    content = cast("object", getattr(message, "content", None))
    raw_calls = cast("object", getattr(message, "tool_calls", None))
    return WireResponse(
        text=_coerce_text_content(content) if content is not None else None,
        tool_calls=(
            tuple(_wire_tool_call(call) for call in cast("list[object]", raw_calls))
            if isinstance(raw_calls, list)
            else ()
        ),
        finish_reason=_str_or_none(getattr(choice, "finish_reason", None)),
        native_finish_reason=_native_finish_reason(choice),
        usage=usage,
        cost=cost,
        service_tier=service_tier,
    )


def _wire_chunk(chunk: ModelResponseStream, *, speed_sent: bool = False) -> WireChunk:
    """Convert one LiteLLM stream frame to :class:`WireChunk`."""
    delta = _chunk_delta_text(chunk)
    return WireChunk(
        text=delta if isinstance(delta, str) else None,
        tool_fragments=_chunk_tool_fragments(chunk),
        finish_reason=_chunk_finish_reason(chunk),
        native_finish_reason=_native_finish_reason(chunk.choices[0]) if chunk.choices else None,
        # ``include_usage`` puts usage on a *final* frame that usually carries
        # no choices; a frame without any usage reports ``None``.
        usage=_wire_usage(chunk) if getattr(chunk, "usage", None) is not None else None,
        cost=_response_cost(chunk),
        service_tier=_served_service_tier(chunk, speed_sent=speed_sent),
    )


def _render_model_response(
    response: WireResponse, cache_usage: WireUsage, cost: float | None, usage_total: WireUsage
) -> ModelResponse:
    """Present a :class:`WireResponse` in the shape instructor parses.

    instructor's handlers for the modes the providers pin (``JSON_SCHEMA``,
    ``JSON``) read only the first choice's content and finish reason; a tool
    mode reads its tool calls. Its usage tally reads ``usage``, and the
    structured transport reads cost from ``_hidden_params["response_cost"]``,
    which a hand-built ``ModelResponse`` starts without. ``usage`` is set only
    when some count was reported: a ``ModelResponse`` built without one has no
    ``usage`` attribute at all, which is what the original reported too.

    ``cache_usage``, ``cost`` and ``usage_total`` are the in-call totals so
    far, not this send's own: instructor rewrites ``usage`` on this same
    object to its in-call total but never touches ``_hidden_params``, so the
    success return, an exhausted repair and :func:`paid_completion_spend` all
    read totals. ``usage_total`` is what :func:`_attempt_usage` falls back on
    when instructor did not rewrite ``usage`` (it rewrites only a completion
    that reported counts).
    """
    message: dict[str, object] = {"role": "assistant", "content": response.text}
    if response.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in response.tool_calls
        ]
    choices: list[dict[str, object]] = (
        [
            {
                "index": 0,
                "finish_reason": response.finish_reason,
                "message": message,
                "provider_specific_fields": {"native_finish_reason": response.native_finish_reason},
            }
        ]
        if response.has_choice
        else []
    )
    usage = response.usage
    reported = any(count is not None for count in (*usage.counts(), usage.reasoning_tokens))
    rendered = (
        ModelResponse(
            choices=choices,
            usage=Usage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                reasoning_tokens=usage.reasoning_tokens,
            ),
        )
        if reported
        else ModelResponse(choices=choices)
    )
    rendered._hidden_params = (  # pyright: ignore[reportPrivateUsage]  # raw-llm — litellm's cost slot
        {
            **({"response_cost": cost} if cost is not None else {}),
            "llmkit_cache_usage": cache_usage,
            "llmkit_usage_total": usage_total,
        }
    )
    return rendered


def _add_count(left: int | None, right: int | None) -> int | None:
    """Sum two reported counts; ``None`` only when neither was reported."""
    return None if left is None and right is None else (left or 0) + (right or 0)


def _add_cost(left: float | None, right: float | None) -> float | None:
    """Sum two reported costs; ``None`` only when neither was reported."""
    return None if left is None and right is None else (left or 0.0) + (right or 0.0)


@dataclass
class _Invocations:
    """Invocation count, the last delivered reasons, the attempt's tiers, and
    the in-call totals over every send that returned.

    ``usage`` and ``cost`` total every send of the attempt (the first ask and
    each schema-repair re-ask); ``last_usage`` is the last send's own counts.
    A count or cost is ``None`` only when no send reported it — unlike
    instructor's own usage tally, which starts from zeros.

    ``answered_request`` is the ``requests`` entry of the dispatch whose answer
    the current invocation handed to instructor, with ``answered_response``
    the rendered completion; both are ``None`` until an invocation's send has
    returned and passed :func:`raise_for_finish`, so a send that raised leaves
    nothing to judge and the previous round's entry is never judged twice.
    :meth:`mark_rejected` and :meth:`mark_accepted` write the round's
    ``outcome`` onto that entry.
    """

    count: int = 0
    native_finish_reason: str | None = None
    finish_reason: str | None = None
    tiers: ServiceTiers = field(default_factory=ServiceTiers)
    cache_usage: WireUsage = field(default_factory=WireUsage)
    usage: WireUsage = field(default_factory=WireUsage)
    last_usage: WireUsage = field(default_factory=WireUsage)
    cost: float | None = None
    answered_request: RequestSnapshot | None = None
    answered_response: ModelResponse | None = None

    def mark_rejected(self, error: Exception, **_metadata: object) -> None:
        """Instructor's ``parse:error`` handler: the answered round was rejected.

        Instructor swallows a handler's exception with a warning, so this does
        nothing that can raise on odd input. A response with no choices is not
        a judged answer and keeps no outcome.
        """
        entry = self.answered_request
        if entry is None or _is_no_choice_error(error, self.answered_response):
            return
        entry["outcome"] = RequestOutcome(status="rejected", errors=_outcome_errors(error))

    def mark_accepted(self) -> None:
        """Record that instructor accepted the answered round's answer."""
        if self.answered_request is not None:
            self.answered_request["outcome"] = RequestOutcome(status="accepted", errors=None)

    def record_send(self, usage: WireUsage, cost: float | None) -> None:
        """Add one returned send's counts and cost to the in-call totals."""
        total = self.usage
        self.usage = WireUsage(
            prompt_tokens=_add_count(total.prompt_tokens, usage.prompt_tokens),
            completion_tokens=_add_count(total.completion_tokens, usage.completion_tokens),
            total_tokens=_add_count(total.total_tokens, usage.total_tokens),
            reasoning_tokens=_add_count(total.reasoning_tokens, usage.reasoning_tokens),
            cache_write_tokens=_add_count(total.cache_write_tokens, usage.cache_write_tokens),
            cached_read_tokens=_add_count(total.cached_read_tokens, usage.cached_read_tokens),
        )
        self.cache_usage = WireUsage(
            cache_write_tokens=self.usage.cache_write_tokens,
            cached_read_tokens=self.usage.cached_read_tokens,
        )
        self.last_usage = usage
        self.cost = _add_cost(self.cost, cost)


async def _instructor_completion(
    *,
    strict: bool,
    call: CallContext,
    invocations: _Invocations,
    requests: list[RequestSnapshot] | None = None,
    **kwargs: object,
) -> ModelResponse:
    """The completion callable handed to ``instructor.from_litellm``.

    Sends instructor's request through :func:`_send` and presents the answer
    with :func:`_render_model_response`, so the structured path crosses the
    same boundary as every other transport. :func:`acompletion_structured`
    binds the keyword-only arguments per call: ``strict`` (see
    :func:`_stricten_json_schema_response_format`), the call's identity, and
    the invocation counter that marks instructor's in-attempt schema-repair
    re-ask. The identity carries instructor's messages, which differ from the
    caller's prompt in ``Mode.JSON``: instructor prepends a schema system
    message when the prompt starts with none, and otherwise appends the schema
    to the existing system message's content, on its own copy of the messages
    (instructor 1.16.0 and later; llmkit requires 1.17.0).
    """
    if strict:
        _stricten_json_schema_response_format(kwargs)
    invocations.count += 1
    invocations.answered_request = None
    invocations.answered_response = None
    messages = kwargs.get("messages")
    call = replace(
        call,
        messages=(
            cast("list[ChatMessage]", messages) if isinstance(messages, list) else call.messages
        ),
        repair=invocations.count > 1,
    )
    response = await _send(WireRequest(kwargs=kwargs, call=call, requests=requests))
    invocations.native_finish_reason = response.native_finish_reason
    invocations.finish_reason = response.finish_reason
    # Each response overwrites: the record describes the last completion, as
    # it does for the native reason.
    invocations.tiers.served = response.service_tier
    # Every send that returned was paid for, whatever it reports: total it
    # before a filter or failure raises, so the error carries the whole
    # attempt (instructor's own tally never sees a send that raised here).
    invocations.record_send(response.usage, response.cost)
    raise_for_finish(
        response.finish_reason,
        response.native_finish_reason,
        partial_text=response.text,
        model=call.model,
        max_tokens=call.max_tokens,
        usage=invocations.usage,
        cost=invocations.cost,
        include_truncation=False,
    )
    rendered = _render_model_response(
        response, invocations.cache_usage, invocations.cost, invocations.usage
    )
    # The answer goes to instructor's schema check now. A refused-temperature
    # reissue appended two entries for this send; the last is the one answered.
    if requests:
        invocations.answered_request = requests[-1]
        invocations.answered_response = rendered
    return rendered


def _outcome_errors(error: Exception) -> list[OutcomeErrorItem] | None:
    """A rejection's validation errors as plain data, without the answer.

    ``include_input`` and ``include_context`` are off so no item quotes the
    rejected answer (it is already in the record). ``loc`` and ``msg`` are
    kept as pydantic wrote them, including any value or key pydantic names
    from the answer (a union tag, a forbidden extra key). Any other parse
    error has no pydantic items and gives ``None``.
    """
    if not isinstance(error, ValidationError):
        return None
    return [
        OutcomeErrorItem(loc=list(item["loc"]), msg=str(item["msg"]), type=str(item["type"]))
        for item in error.errors(include_url=False, include_input=False, include_context=False)
    ]


def _stricten_json_schema_response_format(kwargs: dict[str, object]) -> None:
    """Upgrade only guidance compatible with the existing strict wire shape.

    OpenRouter opts into this upgrade. Open objects and composed contracts
    remain non-strict so the request never silently closes their root or
    claims strict support for applicators the server rejects. So does a schema
    with any nested object that is not already closed
    (``additionalProperties: false``), or any object whose ``required`` does not
    list every property (a field with a default): measured on 2026-11-02,
    OpenAI-served OpenRouter endpoints answer HTTP 400 to both under
    ``strict: true``, and validated the same schemas sent non-strict. Only the
    root is closed here; an ``Optional`` field that is still required passes.
    """
    response_format = kwargs.get("response_format")
    if not isinstance(response_format, dict):
        return
    response_format = cast("dict[str, object]", response_format)
    if response_format.get("type") != "json_schema":
        return
    json_schema = response_format.get("json_schema")
    if not isinstance(json_schema, dict):
        return
    json_schema = cast("dict[str, object]", json_schema)
    schema = json_schema.get("schema")
    if not isinstance(schema, dict):
        return
    schema = cast("dict[str, object]", schema)
    if (
        schema.get("type") != "object"
        or any(key in schema for key in ("$ref", "allOf", "anyOf", "oneOf"))
        or ("additionalProperties" in schema and schema["additionalProperties"] is not False)
        or _has_strict_unsupported_applicator(schema)
        or _has_strict_incompatible_object(schema, root=True)
    ):
        return
    json_schema["strict"] = True
    schema["additionalProperties"] = False


def _has_strict_incompatible_object(schema: dict[str, object], *, root: bool = False) -> bool:
    """Whether an object below *schema* is open, or an object omits a property from ``required``.

    The root may be open (the upgrade closes it); every nested object must
    already be closed. Visits the same locations as
    :func:`_has_strict_unsupported_applicator`.
    """
    properties = schema.get("properties")
    declared = schema.get("type")
    is_object = (
        declared == "object"
        or (isinstance(declared, list) and "object" in cast("list[object]", declared))
        or isinstance(properties, dict)
    )
    if is_object:
        if not root and schema.get("additionalProperties") is not False:
            return True
        if isinstance(properties, dict):
            required = schema.get("required")
            listed = (
                set(cast("list[object]", required)) if isinstance(required, list) else set[object]()
            )
            if not set(cast("dict[str, object]", properties)).issubset(listed):
                return True
    return any(_has_strict_incompatible_object(child) for child in _subschemas(schema))


def _subschemas(schema: dict[str, object]) -> list[dict[str, object]]:
    """The schemas directly below *schema*, at every location that holds one."""
    children: list[object] = []
    for key in ("$defs", "definitions", "properties", "patternProperties", "dependentSchemas"):
        value = schema.get(key)
        if isinstance(value, dict):
            children.extend(cast("dict[str, object]", value).values())
    for key in (
        "additionalProperties",
        "additionalItems",
        "unevaluatedProperties",
        "unevaluatedItems",
        "contains",
        "propertyNames",
        "if",
        "then",
        "else",
        "items",
        "prefixItems",
        "anyOf",
    ):
        value = schema.get(key)
        if isinstance(value, list):
            children.extend(cast("list[object]", value))
        else:
            children.append(value)
    dependencies = schema.get("dependencies")
    if isinstance(dependencies, dict):
        children.extend(cast("dict[str, object]", dependencies).values())
    return [cast("dict[str, object]", child) for child in children if isinstance(child, dict)]


def _has_strict_unsupported_applicator(schema: dict[str, object]) -> bool:
    """Inspect schema locations, leaving annotation payloads uninterpreted."""
    if any(key in schema for key in ("allOf", "oneOf", "not")):
        return True
    return any(_has_strict_unsupported_applicator(child) for child in _subschemas(schema))


async def drain_async_logging(*, timeout: float | None) -> None:
    """Flush LiteLLM's pending async logging on the current event loop.

    LiteLLM doesn't ``await`` its success logging inline. After a successful
    async call it *eagerly constructs* the ``Logging.async_success_handler``
    coroutine and hands it to a module-global ``LoggingWorker`` queue
    (``GLOBAL_LOGGING_WORKER``) to be run as a background task. On the sync
    bridge that coroutine can still be sitting in the queue — created but never
    awaited — when :func:`llmkit.sync.run_sync` closes the loop, and Python then
    emits ``RuntimeWarning: coroutine 'Logging.async_success_handler' was never
    awaited`` to stderr. That is visible noise on an otherwise clean call.

    Calling the worker's own ``flush`` *awaits* every queued coroutine to
    completion, which both performs the logging and clears the queue so no
    coroutine is destroyed unawaited. We bound it with ``timeout`` so a wedged
    callback can't hang the bridge (``flush`` is an unbounded ``queue.join`` on
    its own); past the deadline we give up draining rather than block.

    Best-effort by contract: this reaches into a LiteLLM internal, so any
    failure (the internal moving, no queue yet, the flush erroring) is swallowed
    — draining logging must never turn a successful call into a failed one. Its
    debugs go through :func:`~llmkit._diagnostics.report`, which contains an
    ordinary exception from a host handler (a blocking handler is not).
    """
    try:
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    except Exception:  # pragma: no cover - litellm internal moved
        return
    try:
        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=timeout)
    except TimeoutError:
        _ = report(
            logger, logging.DEBUG, "LiteLLM async-logging drain timed out after %ss", timeout
        )
    except Exception:  # pragma: no cover - best-effort drain
        _ = report(logger, logging.DEBUG, "LiteLLM async-logging drain failed", exc_info=True)


def _reasoning_request_kwargs(
    provider: LLMProviderInterface, effort: ReasoningEffort | None, model: str | None
) -> dict[str, object]:
    """Build provider-owned reasoning kwargs, retaining old providers' fallback.

    ``reasoning_kwargs`` was added after the provider interface shipped, so
    third-party providers may not implement it yet. They retain the original
    flat LiteLLM request shape until they opt into a native translation.
    """
    if effort is None:
        return {}
    try:
        translate = provider.reasoning_kwargs
    except AttributeError:
        # LiteLLM does not know the portable "lowest"; send its "disable" value.
        return {"reasoning_effort": "disable" if effort == "lowest" else effort}
    return translate(effort, model or provider.model)


def _completion_request_kwargs(
    provider: LLMProviderInterface,
    effort: ReasoningEffort | None,
    model: str | None,
    service_tier: ServiceTierRequest | None = None,
) -> dict[str, object]:
    """Merge provider credentials, a reasoning translation and a tier for one request.

    The tier's arguments were translated once, in the call preamble (see
    :func:`llmkit.calls._shared.resolve_tier_request`); they are merged here
    the way the reasoning translation is, ``extra_body`` included, so neither
    overwrites a routing preference the provider's own ``extra_body`` carries.
    """
    request = provider.completion_kwargs()
    for translated in (
        _reasoning_request_kwargs(provider, effort, model),
        dict(service_tier.kwargs) if service_tier is not None else {},
    ):
        request = _merge_request_kwargs(request, translated)
    return request


def _merge_request_kwargs(
    request: dict[str, object], translated: dict[str, object]
) -> dict[str, object]:
    """Merge *translated* over *request*, merging their ``extra_body`` dicts one level deep."""
    native_body = translated.pop("extra_body", None)
    if native_body is None:
        return {**request, **translated}
    if not isinstance(native_body, dict):
        raise TypeError("Provider reasoning extra_body must be a dict")
    native_body = cast("dict[str, object]", native_body)
    existing_body = request.get("extra_body")
    if existing_body is None:
        merged_body = native_body
    elif isinstance(existing_body, dict):
        existing_body = cast("dict[str, object]", existing_body)
        merged_body = {**existing_body, **native_body}
    else:
        raise TypeError("Provider completion extra_body must be a dict")
    return {**request, **translated, "extra_body": merged_body}


def _response_cost(
    raw: object,
) -> float | None:
    """Best-effort USD cost for a completion from its ``_hidden_params``.

    LiteLLM stamps ``response_cost`` onto the completion's
    ``_hidden_params`` (token usage x model pricing). Best-effort: any
    missing/odd shape degrades to ``None`` rather than breaking the call.
    """
    hidden = getattr(raw, "_hidden_params", None)
    if isinstance(hidden, dict):
        cost: object = cast("dict[str, object]", hidden).get("response_cost")
        if isinstance(cost, (int, float)):
            return float(cost)
    return None


def _output_limit_diagnostics(last_completion: object) -> OutputLimitDiagnostics:
    """Best-effort :class:`OutputLimitDiagnostics` from a truncated completion.

    ``last_completion`` is whatever instructor attached to its
    ``IncompleteOutputException``: normally the whole litellm
    ``ModelResponse`` (the OpenAI JSON / JSON-schema handlers every shipped
    provider reaches), but one handler passes a bare ``choices[0]`` and it can
    be ``None``. Pure ``getattr`` like :func:`_wire_usage`, and it never
    raises — the diagnostics degrade, never break or mask the
    :class:`OutputLimitError`. Shape rules: string content is kept as-is
    (``""`` stays ``""``); list-of-blocks content joins its text blocks as
    :func:`_coerce_text_content` does (``""`` when none carry text); absent,
    ``None`` or any other content yields ``partial_text=None`` while the token
    counts are still read; a shape that raises mid-extraction blanks every
    field. A third-party provider in instructor's tool mode puts the partial
    answer in tool-call arguments, which are not read: its ``partial_text`` is
    ``None``.
    """
    try:
        choices = getattr(last_completion, "choices", None)
        choice: object = (
            cast("list[object]", choices)[0]
            if isinstance(choices, list) and choices
            else last_completion
        )
        finish_reason = getattr(choice, "finish_reason", None)
        content = getattr(getattr(choice, "message", None), "content", None)
        partial_text = (
            _coerce_text_content(cast("object", content))
            if isinstance(content, str | list)
            else None
        )
        usage = _wire_usage(last_completion)
        return OutputLimitDiagnostics(
            partial_text=partial_text,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            reasoning_tokens=usage.reasoning_tokens,
        )
    except Exception:
        _ = report(logger, logging.DEBUG, "Could not read output-limit diagnostics", exc_info=True)
        return OutputLimitDiagnostics()


#: The finish reason a provider reports when the output-token limit cut a
#: completion off (LiteLLM maps Gemini's ``MAX_TOKENS`` onto it).
_LENGTH = "length"

# Provider enums: Gemini GenerateContent FinishReason and Cohere Chat/Generate.
# network_error is deliberately excluded until a provider documents its meaning.
FAILURE_NATIVES = frozenset(
    {
        "error",
        "ERROR",
        "MALFORMED_RESPONSE",
        "MALFORMED_FUNCTION_CALL",
        "UNEXPECTED_TOOL_CALL",
        "MISSING_THOUGHT_SIGNATURE",
        "TOO_MANY_TOOL_CALLS",
    }
)


def classify_finish(
    finish_reason: str | None,
    native: str | None,
) -> Literal["complete", "truncated", "failed", "filtered"]:
    """Classify only explicit provider signals; unknowns remain compatible."""
    if finish_reason == "length":
        return "truncated"
    if finish_reason == "content_filter":
        return "filtered"
    if finish_reason == "stop" and native in FAILURE_NATIVES:
        return "failed"
    return "complete"


def raise_for_finish(
    finish_reason: str | None,
    native_finish_reason: str | None,
    *,
    partial_text: str | None,
    model: str,
    max_tokens: int | None,
    usage: WireUsage,
    cost: float | None,
    include_truncation: bool = True,
) -> None:
    """Reject incomplete turns before parsing or caching their content.

    The turn was answered and paid for, so the error carries ``usage`` and
    ``cost`` for the call log.
    """
    kind = classify_finish(finish_reason, native_finish_reason)
    if kind == "truncated" and include_truncation:
        exc = _text_output_limit_error(
            model=model, max_tokens=max_tokens, partial_text=partial_text, usage=usage, cost=cost
        )
        exc.native_finish_reason = native_finish_reason
        raise exc
    if kind in {"failed", "filtered"}:
        error = ProviderFailureError if kind == "failed" else ContentFilterError
        raise error(
            finish_reason=finish_reason,
            native_finish_reason=native_finish_reason,
            partial_text=partial_text,
            model=model,
            usage=usage,
            approximate_cost=cost,
        )


def _text_output_limit_error(
    *,
    model: str,
    max_tokens: int | None,
    partial_text: str | None,
    usage: WireUsage,
    cost: float | None,
) -> OutputLimitError:
    """The :class:`OutputLimitError` for a text completion the provider truncated.

    Built from llmkit's own wire types rather than through
    :func:`_output_limit_diagnostics`, which reads instructor's raw completion.
    Only an explicit ``"length"`` finish reason reaches here, so the reason is
    known; every count is whatever the provider reported, ``None`` otherwise.
    """
    return OutputLimitError(
        model=model,
        max_tokens=max_tokens,
        completion_tokens=usage.completion_tokens,
        usage=usage,
        approximate_cost=cost,
        diagnostics=OutputLimitDiagnostics(
            partial_text=partial_text,
            finish_reason=_LENGTH,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            reasoning_tokens=usage.reasoning_tokens,
        ),
    )


def _schema_repair_retrying(repairs: int = DEFAULT_SCHEMA_REPAIRS) -> AsyncRetrying:
    """instructor's in-call repair budget: *repairs* schema-repair re-asks,
    for a genuine parse failure only.

    *repairs* counts re-asks after the first send, so
    ``stop_after_attempt(repairs + 1)`` bounds the attempt's sends (tenacity
    counts total attempts); the default, :data:`~llmkit.DEFAULT_SCHEMA_REPAIRS`,
    is one re-ask, and ``0`` sends once. llmkit hands instructor this object
    rather than an ``int``, so instructor's own int path, and the
    ``stop_after_delay`` it adds, never apply. The caller has already
    validated *repairs* (:func:`llmkit.options.resolve_call_args`). The
    predicate retries **only** the parse failures in
    :data:`REPAIRABLE_PARSE_ERRORS` — the same set instructor's own int-based
    path restricts to (mirrored, not imported from its private tuple). This is
    the whole point of the custom retrying: instructor's stock ``int``
    ``max_retries`` would re-ask parse errors too, but llmkit added the custom
    object for the truncation carve-out and must not, in doing so, silently
    widen the re-ask to *every* exception. A transport (429/5xx/network) or
    permanent (401/400/403) error therefore fails the predicate and is *not*
    re-asked — otherwise it would be blindly re-sent inside the single
    rate-limiter slot with zero backoff, ignoring ``Retry-After``, doubling the
    real requests one structured call makes.

    The explicit ``IncompleteOutputException`` exclusion is **defense in
    depth**: that class (instructor's truncated-by-the-output-token-limit
    signal, raised *before parsing* for both the OpenAI ``finish_reason ==
    "length"`` and google-genai ``FinishReason.MAX_TOKENS`` shapes) already
    subclasses none of :data:`REPAIRABLE_PARSE_ERRORS`, so the parse-only
    predicate declines it today. The exclusion stays load-bearing in case a
    future instructor reparents the class under a parse error — the
    no-re-ask-on-truncation guarantee (a re-ask on an identical token budget
    can only truncate again) must not silently vanish. When declined, tenacity
    propagates ``IncompleteOutputException`` **bare** (no wrap);
    :func:`acompletion_structured` re-raises
    :class:`~llmkit.exceptions.OutputLimitError` at the boundary.

    An empty choice list likewise has no answer to repair. Instructor 1.18
    can re-ask it where earlier versions crashed in the re-ask handler;
    decline that parse error explicitly so the outer validation budget remains
    its only retry budget on both versions.

    ``reraise=True`` matches instructor's own int path exactly. It changes only
    the cause chain, not whether instructor wraps: any non-``IncompleteOutput``
    exception escaping this loop — a declined transport/permanent error (**1**
    call) or an exhausted parse re-ask (``repairs + 1`` calls) — is caught by
    instructor's blanket ``except Exception as e: raise
    InstructorRetryException(...) from e``, so the type escaping instructor is
    always ``InstructorRetryException``. What ``reraise`` controls is
    ``__cause__``: the raw last error (``reraise=True``) rather than a tenacity
    ``RetryError`` hop. The wrap shape is therefore uniform — ``__cause__`` is
    the raw provider error on the declined path and the raw last parse error on
    the exhausted path — and :func:`~llmkit.exceptions.underlying_provider_error`
    unwraps both. :func:`acompletion_structured` then re-owns the exhausted
    parse path as :class:`~llmkit.exceptions.StructuredOutputError`, so only
    the declined (transport/permanent) path reaches a caller as
    ``InstructorRetryException``.

    Built fresh per call — tenacity retrying objects mutate internal iteration
    state, so a shared module-level instance would race across concurrent
    structured calls on the same loop.
    """
    return AsyncRetrying(
        stop=stop_after_attempt(repairs + 1),
        retry=retry_if_exception(
            lambda e: (
                isinstance(e, REPAIRABLE_PARSE_ERRORS)
                and not isinstance(e, IncompleteOutputException)
                and not _is_no_choice_error(e, getattr(e, "raw_response", None))
            )
        ),
        reraise=True,
    )


def _coerce_text_content(content: object) -> str:
    """Coerce a completion's ``message.content`` to a single string.

    Most providers return a plain ``str`` for a text completion, but some
    return a *list* of content blocks — dicts shaped like
    ``{"type": "text", "text": "..."}`` (or SDK objects exposing a ``text``
    attribute). This concatenates the text of every such block so
    :func:`acompletion_text` always honours its ``str`` return annotation
    (and the README's "coerces provider list-content blocks" promise), and
    degrades to ``""`` for ``None``/empty. Best-effort: blocks without
    string text (images, thinking, unknown shapes) are skipped rather than
    breaking the call.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in cast("list[object]", content):
            text = (
                cast("dict[str, object]", block).get("text")
                if isinstance(block, dict)
                else getattr(block, "text", None)
            )
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return ""


def _chunk_delta_text(chunk: ModelResponseStream) -> str | None:
    """Extract the first choice's textual delta from a stream chunk.

    LiteLLM assigns ``StreamingChoices.delta`` inside ``__init__`` rather than
    as an annotated class attribute, so the static type of
    ``chunk.choices[0].delta`` is ``Unknown``. We narrow that hop to its real
    runtime type here so the streaming loop reads a precise ``str | None`` —
    the one place that knows the litellm stream object's shape (raw-llm).

    ``Delta.content`` needed the same treatment until litellm 1.95.0 annotated
    it as ``str | None``; the cast is now redundant and ``reportUnnecessaryCast``
    rejects it.
    """
    if not chunk.choices:
        # Metadata-only / keepalive frames carry no choice to index — e.g. the
        # Gemini provider emits ``ModelResponseStream(choices=[])`` for frames
        # with no candidate. Return ``None`` so the streaming loop's ``if delta:``
        # skips the frame, rather than raising ``IndexError`` and killing the
        # stream mid-flight (the error is not retried once content has yielded).
        return None
    choice: StreamingChoices = chunk.choices[0]
    delta: Delta = choice.delta
    return delta.content


def _call_context(
    kind: CallKind,
    prompt: str | Sequence[ChatMessage],
    messages: Sequence[ChatMessage],
    provider: LLMProviderInterface,
    *,
    model: str,
    temperature: float | None,
    timeout: float | None,
    max_tokens: int | None,
    reasoning_effort: ReasoningEffort | None,
    feature: str | None,
    label: str | None,
    call_id: str | None,
    attempt: int | None,
    service_tier: str | None = None,
    repair: bool = False,
    output_schema: type[BaseModel] | None = None,
    tools: Sequence[ToolDefinition] = (),
    tool_choice: ToolChoice | None = None,
) -> CallContext:
    """The :class:`CallContext` a transport attaches to its wire request."""
    return CallContext(
        kind=kind,
        repair=repair,
        prompt=prompt,
        messages=messages,
        model=model,
        provider=provider.name,
        temperature=temperature,
        timeout=timeout,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        service_tier=service_tier,
        feature=feature,
        label=label,
        call_id=call_id,
        attempt=attempt,
        output_schema=output_schema,
        tools=tools,
        tool_choice=tool_choice,
    )


async def acompletion_structured[T: BaseModel](
    prompt: str | Sequence[ChatMessage],
    output_schema: type[T],
    *,
    temperature: float | None,
    model: str | None,
    timeout: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    service_tier: ServiceTierRequest | None = None,
    provider: LLMProviderInterface | None = None,
    feature: str | None = None,
    label: str | None = None,
    call_id: str | None = None,
    attempt: int | None = None,
    schema_repairs: int = DEFAULT_SCHEMA_REPAIRS,
    requests: list[RequestSnapshot] | None = None,
) -> tuple[T, float | None, WireUsage, str, str | None, str | None]:
    """Structured completion via instructor pinned to the provider's mode.

    Uses ``create_with_completion`` so the parsed model *and* the raw
    completion (for cost) are both in hand. instructor's in-call schema-repair
    budget is ``schema_repairs`` re-asks (one by default, so two sends at
    most) and restricted to genuine *parse* failures — a transport
    or permanent provider error is **not** re-asked in-call (it would only be a
    blind, backoff-free re-send inside the rate-limiter slot; the cross-call
    layer handles it). A completion truncated by the output-token limit
    (``finish_reason='length'``) is likewise **never** re-asked, because an
    identical token budget can only truncate again; it surfaces immediately as
    :class:`~llmkit.exceptions.OutputLimitError` carrying the truncated
    attempt's diagnostics (see :func:`_schema_repair_retrying`).
    The budget is kept separate from the transient-error retry layer
    (``with_retries`` in :mod:`llmkit.retry`), which owns the cross-call
    429/503/5xx and schema-validation budgets — and which likewise never
    retries an ``OutputLimitError``.

    ``max_tokens`` caps the completion length when set; it is only included
    in the underlying call when not ``None``, so the default produces a
    request byte-identical to the prior behaviour (no ``max_tokens`` key).
    LiteLLM accepts ``max_tokens`` as a standard cross-provider kwarg and
    instructor forwards extra kwargs to the wrapped completion, so no
    per-provider branching is needed.

    ``temperature`` is forwarded the same way: only when not ``None``. A
    resolved ``None`` — llmkit's :data:`~llmkit.DEFAULT_TEMPERATURE` — sends
    no ``temperature`` key at all, so the provider's default sampling applies
    (Google is retiring sampling parameters on Gemini). An explicit number is
    forwarded; a refusal of it as unsupported for the model is absorbed by
    :func:`_acompletion`, which re-issues the request once without it.

    ``reasoning_effort`` controls provider thinking/reasoning tokens (e.g.
    ``"lowest"`` asks for the least thinking the model supports, and
    ``"disable"`` turns it off or raises before transport). When ``None``, the
    :pyattr:`~llmkit.providers.LLMProviderInterface.reasoning_effort` of the
    provider the call runs on is used (the registered one, or ``provider``);
    an explicit value here overrides it for this call. The kwarg is only
    included when the resolved value is not ``None``, so the default request
    is byte-identical to before.

    ``provider`` is the provider this call runs on (``None`` builds the
    registered one), so calls in one program can go to different providers
    without changing the registration.

    Returns ``(parsed, approximate_cost, usage, text, native_finish_reason,
    finish_reason)``, the two reasons the last completion's, where ``usage`` is the
    completion's full :class:`~llmkit._transport.WireUsage` (each ``None`` when absent from normalized usage) for
    the call log, and it and ``approximate_cost`` are in-call totals over every
    send (the first ask and each schema-repair re-ask), and ``text`` is the answer text instructor validated, which
    the response cache stores. Validation is strict JSON mode.
    """
    provider = provider if provider is not None else build_provider()
    effort = resolve_reasoning_effort(reasoning_effort, provider)
    litellm_model = provider.litellm_model(model)
    request_kwargs = _completion_request_kwargs(provider, effort, model, service_tier)
    tiers = _attempt_service_tiers(service_tier)
    # The completion callable is the library's seam under instructor: it sends
    # through the transport boundary, and providers that opt in via
    # ``strict_json_schema`` (OpenRouter) get their ``response_format``
    # upgraded to strict enforcement on the way when the schema qualifies. ``inspect.iscoroutinefunction``
    # sees through the partial, so instructor still builds its async client.
    messages = wire_messages(prompt)
    call = _call_context(
        "structured",
        prompt,
        messages,
        provider,
        model=litellm_model,
        temperature=temperature,
        timeout=timeout,
        max_tokens=max_tokens,
        reasoning_effort=effort,
        service_tier=service_tier.tier if service_tier is not None else None,
        feature=feature,
        label=label,
        call_id=call_id,
        attempt=attempt,
        output_schema=output_schema,
    )
    invocations = _Invocations(tiers=tiers)
    completion = functools.partial(
        _instructor_completion,
        strict=provider.strict_json_schema,
        call=call,
        invocations=invocations,
        requests=requests,
    )
    # instructor's ``from_litellm`` is overloaded on whether the completion is
    # sync or async; basedpyright has been seen to resolve the *sync* overload
    # for our async completion callable on some platforms (CI x86_64 vs local
    # arm64), which then types ``create_with_completion`` as a non-awaitable
    # ``tuple`` and breaks the ``await`` below. Pin the async client across
    # platforms by casting through ``object`` — the escape pyright itself
    # recommends when the two inferred types don't overlap, and which is neither
    # a redundant cast (on the async platform) nor an invalid one (on the sync
    # platform). raw-llm — the instructor boundary.
    client = cast(
        "instructor.AsyncInstructor",
        cast("object", instructor.from_litellm(completion, mode=provider.instructor_mode)),
    )
    # Per call, so each round's verdict lands on this call's own entries.
    # Instructor emits ``parse:error`` for every rejected answer before it
    # re-asks or gives up; acceptance has no hook, so it is marked below.
    hooks = Hooks()
    hooks.on("parse:error", invocations.mark_rejected)
    async with GlobalRateLimiter.acquire_async(provider.name) as slot:
        try:
            result = await client.chat.completions.create_with_completion(
                model=litellm_model,
                messages=messages,  # pyright: ignore[reportArgumentType]  # raw-llm — instructor over-strict ChatCompletionMessageParam
                response_model=_strict_response_schema(output_schema),
                # instructor's in-call schema-repair budget: ``schema_repairs``
                # re-asks (one by default), and only for a genuine
                # parse failure — never for a length truncation, a transport, or
                # a permanent error (see _schema_repair_retrying). Built per
                # call — tenacity retrying objects mutate iteration state. The
                # cross-call transient/validation budgets live in llmkit.retry.
                max_retries=_schema_repair_retrying(schema_repairs),
                hooks=hooks,
                # Instructor 1.18 also applies this flag to the outgoing
                # schema. Wire strictness belongs to our provider/shape guard,
                # while the response subclass enforces strict JSON validation
                # independently, inside instructor's repair loop.
                strict=False,
                **{**request_kwargs, **({"timeout": timeout} if timeout is not None else {})},  # pyright: ignore[reportArgumentType]  # raw-llm — provider-owned credential/native kwargs
                **({"max_tokens": max_tokens} if max_tokens is not None else {}),
                # Gate temperature like max_tokens / reasoning_effort: a
                # ``None`` resolved value sends no ``temperature`` key at all
                # (not an explicit ``None`` kwarg), so the provider's default
                # sampling applies — see options.resolve_call_args. The
                # identity check keeps ``0.0`` a real, forwarded value.
                **({"temperature": temperature} if temperature is not None else {}),
                # One schema, one tool call: on the Claude routes a schema can
                # travel as a synthetic tool the model may call twice, splitting
                # the answer (see BaseProvider._single_tool_call_per_schema).
                # Gated like the two above, so every other provider's request is
                # unchanged; never sent by the tool-calling functions.
                **({"parallel_tool_calls": False} if provider.single_tool_call_per_schema else {}),
            )
        except IncompleteOutputException as e:
            # The declined re-ask propagates instructor's exception bare (no
            # InstructorRetryException wrap) — re-own it at the boundary so
            # callers see one llmkit type carrying what the truncated
            # completion reported (partial text, finish reason, token counts)
            # for the caller and the call log to judge — a truncation alone
            # does not say whether the budget or the output was at fault —
            # with the instructor original on the cause chain.
            #
            # After an in-call repair instructor's ``last_completion`` carries
            # its in-call usage total, so the counts that describe the
            # truncated send itself come from that send's own usage; the
            # attempt's ``usage`` stays the in-call total, and its cost is the
            # running total (one instructor handler attaches a bare choice,
            # which has no cost slot). The truncated send was paid for, so the
            # total is debited like every other ending.
            truncated = invocations.last_usage
            diagnostics = replace(
                _output_limit_diagnostics(e.last_completion),
                prompt_tokens=truncated.prompt_tokens,
                completion_tokens=truncated.completion_tokens,
                total_tokens=truncated.total_tokens,
                reasoning_tokens=truncated.reasoning_tokens,
            )
            truncated_usage = _attempt_usage(e.last_completion, invocations.usage)
            slot.record_tokens(truncated_usage.debit())
            raise OutputLimitError(
                model=litellm_model,
                max_tokens=max_tokens,
                completion_tokens=truncated.completion_tokens,
                diagnostics=diagnostics,
                usage=truncated_usage,
                approximate_cost=invocations.cost,
                native_finish_reason=invocations.native_finish_reason,
            ) from e
        except InstructorRetryException as e:
            # Re-own explicit finish failures and exhausted parse failures.
            # A declined transport or
            # permanent cause keeps instructor's wrap, which the retry layer and
            # the rate limiter unwrap via underlying_provider_error.
            cause = underlying_provider_error(e)
            if isinstance(cause, FinishReasonError):
                slot.record_tokens(cause.usage.debit())
                raise cause from e
            last_completion = getattr(e, "last_completion", None)
            # A failed parse was still paid for: the last rendered completion
            # carries instructor's in-call usage total (as on success, below),
            # which the TPM limiter is debited and the call log records.
            failed_usage = _attempt_usage(last_completion, invocations.usage)
            failed_cost = _response_cost(last_completion)
            if _is_no_choice_error(cause, last_completion):
                slot.record_tokens(failed_usage.debit())
                # A missing answer spends only the outer validation budget.
                # Older instructor versions crash while preparing its re-ask;
                # newer ones expose the parse error we explicitly decline.
                raise StructuredOutputError(
                    f"structured answer for {output_schema.__name__} failed validation: "
                    + "the provider returned no choices",
                    schema_name=output_schema.__name__,
                    raw_text=None,
                    errors=None,
                    attempt=attempt,
                    model=litellm_model,
                    provider=provider.name,
                    native_finish_reason=invocations.native_finish_reason,
                    finish_reason=invocations.finish_reason,
                    usage=failed_usage,
                    approximate_cost=failed_cost,
                ) from e
            # Debited whatever ends the call: a re-ask that fails on transport
            # after a parse failure still paid for the rejected completion.
            slot.record_tokens(failed_usage.debit())
            if not isinstance(cause, REPAIRABLE_PARSE_ERRORS):
                raise
            # Word the message by the re-asks that actually ran: with an
            # allowance of zero no repair happened, and saying otherwise would
            # put a false claim in the call log's ``error`` field.
            reasks = max(e.n_attempts - 1, 0)
            repair_note = (
                "with no in-call repair"
                if reasks == 0
                else f"after {reasks} in-call repair re-ask{'s' if reasks != 1 else ''}"
            )
            raise StructuredOutputError(
                f"structured answer for {output_schema.__name__} failed validation "
                + f"{repair_note} ({validation_failure_summary(cause)})",
                schema_name=output_schema.__name__,
                raw_text=_completion_text(last_completion),
                errors=cause.errors(include_url=False)
                if isinstance(cause, ValidationError)
                else None,
                attempt=attempt,
                model=litellm_model,
                provider=provider.name,
                native_finish_reason=invocations.native_finish_reason,
                finish_reason=invocations.finish_reason,
                usage=failed_usage,
                approximate_cost=failed_cost,
            ) from e
        # instructor types the raw completion half of the tuple as Any. It is
        # the last rendered response, whose usage instructor's tally has
        # rewritten to the whole in-call total, so it is read back rather than
        # the last wire response.
        parsed, raw_completion = cast("tuple[object, object]", result)
        invocations.mark_accepted()
        response = _wire_response(raw_completion)
        usage = _attempt_usage(raw_completion, invocations.usage)
        slot.record_tokens(usage.debit())
    # The text instructor validated: every shipped mode parses
    # ``choices[0].message.content`` as it stands, so it is what a cache stores.
    text = _completion_text(raw_completion) or ""
    return (
        _as_output_schema(parsed, output_schema, text),
        response.cost,
        usage,
        text,
        invocations.native_finish_reason,
        invocations.finish_reason,
    )


def paid_completion_spend(
    exc: BaseException,
) -> tuple[WireUsage, float | None] | None:
    """The ``(usage, cost)`` of a paid completion carried on instructor's wrap.

    A schema-repair re-ask that then fails on transport or a permanent error
    escapes :func:`acompletion_structured` as instructor's
    ``InstructorRetryException`` (the retry layer classifies through it), whose
    ``last_completion`` is the rejected answer that was already paid for. The
    structured lane's call log records its usage and cost from here, both
    in-call totals over the sends that returned. ``None`` when *exc* is not
    that wrap or carries neither reported usage nor a cost (the transport
    failed before any completion arrived).
    """
    if not isinstance(exc, InstructorRetryException):
        return None
    completion = getattr(exc, "last_completion", None)
    usage = _attempt_usage(completion)
    cost = _response_cost(completion)
    if cost is None and all(
        value is None
        for value in (*usage.counts(), usage.cache_write_tokens, usage.cached_read_tokens)
    ):
        return None
    return usage, cost


def _is_no_choice_error(cause: BaseException, last_completion: object) -> bool:
    """Recognize current empty-choice parse errors and the older re-ask crash."""
    if not isinstance(cause, (IndexError, ResponseParsingError)):
        return False
    if isinstance(cause, IndexError) and isinstance(cause.__context__, ResponseParsingError):
        return True
    choices = getattr(last_completion, "choices", None)
    return isinstance(choices, Sequence) and not choices


def _strict_response_schema[T: BaseModel](output_schema: type[T]) -> type[T]:
    """Keep JSON validation strict without enabling instructor's wire rewrite.

    Instructor 1.18 uses its ``strict`` option for both Pydantic validation and
    wire-schema normalization. The latter rejects arbitrary objects and closes
    open nested objects before our selective provider guard can inspect them.
    Give it a private subclass which validates through the caller's original
    schema with strict JSON rules regardless of that option. This runs inside
    its normal parsing/repair loop, so lax-only data still earns a repair.

    The original class is never patched; concurrent calls and cache decoding
    keep their own schema. Instructor may subclass this adapter again, but the
    method deliberately delegates to the original class, preserving its custom
    validators, root-model behavior, and input semantics across both versions.
    """

    def validate_json(
        _cls: type[BaseModel],
        json_data: str | bytes | bytearray,
        *,
        context: object | None = None,
        **_kwargs: object,
    ) -> T:
        return output_schema.model_validate_json(json_data, strict=True, context=context)

    # type() cannot express that its dynamic base is precisely T.
    return cast(
        "type[T]",
        type(
            output_schema.__name__,
            (output_schema,),
            {
                "__module__": output_schema.__module__,
                "__doc__": output_schema.__doc__,
                "model_validate_json": classmethod(validate_json),
            },
        ),
    )


def _completion_text(completion: object) -> str | None:
    """The first choice's message text of *completion*, best-effort.

    For :class:`~llmkit.exceptions.StructuredOutputError`'s ``raw_text``:
    instructor attaches the failed attempt's rendered completion as
    ``last_completion``, and every shipped mode reads the answer from
    ``choices[0].message.content``. ``None`` when anything on the way is
    missing or the content is not a string.
    """
    choices = getattr(completion, "choices", None)
    if not isinstance(choices, Sequence) or not choices:
        return None
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    return content if isinstance(content, str) else None


def _as_output_schema[T: BaseModel](parsed: object, output_schema: type[T], text: str) -> T:
    """The answer as an instance of *output_schema*, validated once from *text*.

    instructor validates the answer through a response-model subclass to
    drive its repair re-ask. The instance returned is built by
    validating the same answer *text* once, strictly, into the caller's own
    class: the step a cache hit takes, so a paid answer and its hit agree by
    construction. Nothing instructor produced is serialized and validated
    again, so a validator that transforms its input sees the model's text
    once, a lossy serializer (``SecretStr``, rounding) never touches the
    value, and whatever the schema's validators and ``model_post_init`` build
    (a subclass instance, back-references, slots) is built for the object the
    caller receives.

    Only when there is no answer text (a host-defined provider whose mode
    answers outside the message content) or the second validation unexpectedly
    fails is instructor's answer rebuilt from its dump instead, with a warning
    in the second case.

    Raises :class:`~llmkit.exceptions.UnsupportedSchemaError` when instructor
    returned something that is not an instance of the schema.
    """
    if not isinstance(parsed, output_schema):
        raise UnsupportedSchemaError(
            f"output_schema {output_schema.__name__} parsed into {type(parsed).__name__}, "
            + "not an instance of the schema; instructor DSL classes are not supported"
        )
    if text:
        try:
            return output_schema.model_validate_json(text, strict=True)
        except Exception as exc:
            _ = report(
                logger,
                logging.WARNING,
                "Structured answer for %s validated in instructor but not on its own "
                + "text (%s); returning instructor's answer",
                output_schema.__name__,
                type(exc).__name__,
            )
    try:
        return output_schema.model_validate_json(parsed.model_dump_json(by_alias=True))
    except Exception:
        return parsed


async def acompletion_text(
    prompt: str | Sequence[ChatMessage],
    *,
    temperature: float | None,
    model: str | None,
    timeout: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    service_tier: ServiceTierRequest | None = None,
    provider: LLMProviderInterface | None = None,
    feature: str | None = None,
    label: str | None = None,
    call_id: str | None = None,
    attempt: int | None = None,
    requests: list[RequestSnapshot] | None = None,
) -> tuple[str, float | None, WireUsage, str | None, str | None]:
    """Plain-text completion via LiteLLM.

    ``reasoning_effort`` controls provider thinking tokens, resolved against
    the provider's configured value when ``None`` (an explicit value
    overrides it); the kwarg is only forwarded when the resolved value is
    not ``None``. ``temperature`` is forwarded only when not ``None`` — a
    resolved ``None`` sends no ``temperature`` key at all (the provider's
    default sampling applies). ``provider`` is the provider this
    call runs on (``None`` builds the registered one).

    Returns ``(text, approximate_cost, usage, native_finish_reason, finish_reason)``,
    the mapped ``finish_reason`` ``None`` for a response with no choice, ``usage`` being the
    :class:`~llmkit._transport.WireUsage` the call log records. The text is the first
    choice's message content coerced to a string via
    :func:`_coerce_text_content` (list content blocks joined; an empty string
    when the provider returns none).

    Raises :class:`~llmkit.exceptions.OutputLimitError` when the provider
    reports ``finish_reason="length"``, after the slot has debited the
    response's usage: the cut-off text travels in its diagnostics rather than
    being returned as a complete answer. Known provider failures and content
    filters raise owned errors; unknown or missing reasons return normally.
    """
    provider = provider if provider is not None else build_provider()
    effort = resolve_reasoning_effort(reasoning_effort, provider)
    request_kwargs = _completion_request_kwargs(provider, effort, model, service_tier)
    tiers = _attempt_service_tiers(service_tier)
    litellm_model = provider.litellm_model(model)
    messages = wire_messages(prompt)
    call = _call_context(
        "text",
        prompt,
        messages,
        provider,
        model=litellm_model,
        temperature=temperature,
        timeout=timeout,
        max_tokens=max_tokens,
        reasoning_effort=effort,
        service_tier=service_tier.tier if service_tier is not None else None,
        feature=feature,
        label=label,
        call_id=call_id,
        attempt=attempt,
    )
    request = WireRequest(
        kwargs={
            "model": litellm_model,
            "messages": messages,
            # Gate temperature like max_tokens / reasoning_effort: a
            # ``None`` resolved value sends no ``temperature`` key at all,
            # so the provider's default sampling applies. Identity check
            # keeps ``0.0`` a real, forwarded value.
            **({"temperature": temperature} if temperature is not None else {}),
            **request_kwargs,
            **({"timeout": timeout} if timeout is not None else {}),
            # Gate max_tokens like the structured/stream paths: an unset cap
            # sends no ``max_tokens`` key at all (not an explicit ``None``), so
            # the request stays byte-identical to prior behaviour. Creds are
            # splatted first to match the structured/stream helpers exactly.
            **({"max_tokens": max_tokens} if max_tokens is not None else {}),
        },
        call=call,
        requests=requests,
    )
    async with GlobalRateLimiter.acquire_async(provider.name) as slot:
        response = await _send(request)
        tiers.served = response.service_tier
        slot.record_tokens(response.usage.debit())
        raise_for_finish(
            response.finish_reason,
            response.native_finish_reason,
            partial_text=response.text,
            model=litellm_model,
            max_tokens=max_tokens,
            usage=response.usage,
            cost=response.cost,
            include_truncation=False,
        )
    raise_for_finish(
        response.finish_reason,
        response.native_finish_reason,
        partial_text=response.text,
        model=litellm_model,
        max_tokens=max_tokens,
        usage=response.usage,
        cost=response.cost,
    )
    # A response with no choice, or no content, is an empty answer.
    text = response.text if response.text is not None else ""
    return (
        text,
        response.cost,
        response.usage,
        response.native_finish_reason,
        response.finish_reason,
    )


def _float_or_none(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _wire_answer(raw: object) -> DecisionAnswer | WireRefusal:
    """One of LiteLLM's neutral decision answers as llmkit's own type.

    The only code that reads LiteLLM's answer objects. A refusal, a ``box``
    answer (llmkit never asks a box question) and anything whose fields do not
    read as the documented types all become :class:`WireRefusal`: the question
    went unanswered as far as the caller can tell.
    """
    kind = getattr(raw, "type", None)
    if kind == "predicate":
        probability = _float_or_none(getattr(raw, "probability", None))
        if probability is not None:
            return PredicateAnswer(probability=probability)
    elif kind == "choice":
        choice = cast("object", getattr(raw, "choice", None))
        entries = cast("object", getattr(raw, "probabilities", None))
        if isinstance(choice, (str, bool)) and isinstance(entries, (tuple, list)):
            probabilities: list[ChoiceProbability] = []
            for entry in cast("Sequence[object]", entries):
                value = cast("object", getattr(entry, "value", None))
                probability = _float_or_none(getattr(entry, "probability", None))
                if not isinstance(value, (str, bool)) or probability is None:
                    return WireRefusal()
                probabilities.append(ChoiceProbability(value=value, probability=probability))
            return ChoiceAnswer(
                choice=choice,
                probabilities=tuple(probabilities),
                confidence=_float_or_none(getattr(raw, "confidence", None)),
            )
    elif kind == "score":
        score = _float_or_none(getattr(raw, "score", None))
        entries = cast("object", getattr(raw, "probabilities", None))
        if score is not None and isinstance(entries, (tuple, list)):
            levels: list[ScoreProbability] = []
            for entry in cast("Sequence[object]", entries):
                value = cast("object", getattr(entry, "value", None))
                label = cast("object", getattr(entry, "label", None))
                probability = _float_or_none(getattr(entry, "probability", None))
                if type(value) is not int or not isinstance(label, str) or probability is None:
                    return WireRefusal()
                levels.append(ScoreProbability(value=value, label=label, probability=probability))
            return ScoreAnswer(
                score=score,
                probabilities=tuple(levels),
                confidence=_float_or_none(getattr(raw, "confidence", None)),
            )
    return WireRefusal()


def _wire_decision(raw: object, questions: Mapping[str, DecisionQuestion]) -> WireDecision:
    """LiteLLM's decision response as a :class:`WireDecision`, one entry per question.

    LiteLLM returns the answers in question order, each echoing its
    question's ``name``. An answer is matched by that name; one that carries
    no name is matched by its position, but only to a question no named
    answer claimed; a question with no answer, or with an
    answer of another kind, is a refusal, as LiteLLM itself treats a missing
    or mismatched provider answer.
    """
    raw_answers = cast("object", getattr(raw, "answers", None))
    listed: list[object] = (
        list(cast("Sequence[object]", raw_answers))
        if isinstance(raw_answers, (tuple, list))
        else []
    )
    # Names first, then positions for the questions no named answer claimed,
    # so a nameless answer can never displace a named one.
    names = list(questions)
    by_name: dict[str, object] = {}
    for answer in listed:
        name = cast("object", getattr(answer, "name", None))
        if isinstance(name, str):
            _ = by_name.setdefault(name, answer)
    for position, answer in enumerate(listed):
        if not isinstance(getattr(answer, "name", None), str) and position < len(names):
            _ = by_name.setdefault(names[position], answer)
    answers: dict[str, DecisionAnswer | WireRefusal] = {}
    for name, question in questions.items():
        found = by_name.get(name)
        answer = _wire_answer(found) if found is not None else WireRefusal()
        if not isinstance(answer, WireRefusal) and not answer_matches(question, answer):
            answer = WireRefusal()
        answers[name] = answer
    usage = cast("object", getattr(raw, "usage", None))
    input_tokens = cast("object", getattr(usage, "input_tokens", None))
    output_tokens = cast("object", getattr(usage, "output_tokens", None))
    total_tokens = cast("object", getattr(usage, "total_tokens", None))
    prompt = input_tokens if type(input_tokens) is int else None
    completion = output_tokens if type(output_tokens) is int else None
    total = total_tokens if type(total_tokens) is int else None
    if total is None and (prompt is not None or completion is not None):
        total = (prompt or 0) + (completion or 0)
    return WireDecision(
        answers=answers,
        usage=WireUsage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total),
        cost=_response_cost(raw),
    )


async def _adecisions(**kwargs: object) -> object:
    """Typed boundary over ``litellm.adecisions``, normalizing transient errors.

    Resolved inside the call, like :func:`_acompletion`, so the library's own
    tests can patch ``llmkit._litellm.litellm.adecisions``. LiteLLM's own
    retry wrapper acts on ``acompletion`` only, so a decision attempt is one
    request and llmkit's retry policy is the only retry.
    """
    adecisions = cast("Callable[..., Coroutine[object, object, object]]", litellm.adecisions)
    try:
        return await adecisions(**kwargs)
    except Exception as e:
        normalized = normalize_transient_provider_error(e)
        if normalized is not e:
            raise normalized from e
        raise


async def adecide(
    input: str,
    questions: Mapping[str, DecisionQuestion],
    *,
    model: str,
    provider: LLMProviderInterface,
    timeout: float | None = None,
    feature: str | None = None,
    label: str | None = None,
    call_id: str | None = None,
    attempt: int | None = None,
) -> WireDecision:
    """One decision round trip through ``litellm.adecisions``.

    Runs inside the route's rate-limiter slot, the same slot, adaptive limit
    and circuit breaker the route's chat calls use (keyed by the provider's
    ``name``), and debits the response's input tokens from its
    tokens-per-minute budget. An installed :mod:`llmkit.testing` double
    answers through its ``decide`` hook instead of the provider, under the
    same deadline.

    The request is LiteLLM's vendor-neutral shape: the input as text and the
    questions as a list, each carrying its name. ``model`` is the bare model
    id; the provider adds its routing prefix. The provider's
    ``completion_kwargs()`` supply the credential and endpoint; nothing else
    from the chat path (temperature, reasoning, service tier) is sent.
    ``timeout`` is forwarded and enforced as a deadline (see :func:`_within`).
    """
    litellm_model = provider.litellm_model(model)
    call = DecisionContext(
        input=input,
        questions=questions,
        model=litellm_model,
        provider=provider.name,
        timeout=timeout,
        feature=feature,
        label=label,
        call_id=call_id,
        attempt=attempt,
    )
    async with GlobalRateLimiter.acquire_async(provider.name) as slot:
        double = active_double()
        if double is not None:
            decide = cast(
                "Callable[[DecisionContext], Awaitable[WireDecision]] | None",
                getattr(double, "decide", None),
            )
            if decide is None:
                raise TypeError(
                    f"the installed transport double {type(double).__name__} has no decide() "
                    + "hook, so it cannot answer a decision call; install a "
                    + "llmkit.testing fake with decide="
                )
            response = await _within(timeout, decide(call))
        else:
            # One merge, the call's timeout winning, as on the chat path; the
            # deadline is read from the merged request, so a numeric timeout
            # the provider's own kwargs carry is enforced too.
            request: dict[str, object] = {
                **provider.completion_kwargs(),
                **({"timeout": timeout} if timeout is not None else {}),
            }
            raw = await _within(
                _deadline(request),
                _adecisions(
                    model=litellm_model,
                    input=input,
                    questions=[
                        question_data(name, question) for name, question in questions.items()
                    ],
                    **request,
                ),
            )
            response = _wire_decision(raw, questions)
        slot.record_tokens(response.usage.debit())
    return response


async def acompletion_tools(
    prompt: str | Sequence[ChatMessage],
    tools: Sequence[ToolDefinition],
    *,
    repair: Sequence[ChatMessage] = (),
    tool_choice: ToolChoice | None,
    temperature: float | None,
    model: str | None,
    timeout: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    service_tier: ServiceTierRequest | None = None,
    provider: LLMProviderInterface | None = None,
    response_format: dict[str, object] | None = None,
    output_schema: type[BaseModel] | None = None,
    feature: str | None = None,
    label: str | None = None,
    call_id: str | None = None,
    attempt: int | None = None,
    requests: list[RequestSnapshot] | None = None,
) -> tuple[
    str | None,
    list[object],
    str | None,
    WireUsage,
    float | None,
    str | None,
]:
    """One tool completion, including mapped/native reasons, with limiter and TPM debit."""
    provider = provider if provider is not None else build_provider()
    guard_tool_choice(provider, tool_choice)
    effort = resolve_reasoning_effort(reasoning_effort, provider)
    request_kwargs = _completion_request_kwargs(provider, effort, model, service_tier)
    tiers = _attempt_service_tiers(service_tier)
    if response_format is not None and provider.strict_json_schema:
        _stricten_json_schema_response_format({"response_format": response_format})
    choice: object = tool_choice
    if isinstance(tool_choice, ToolName):
        choice = {"type": "function", "function": {"name": tool_choice.value}}
    litellm_model = provider.litellm_model(model)
    messages = [*wire_messages(prompt), *wire_messages(repair)]
    call = _call_context(
        "tool",
        prompt,
        messages,
        provider,
        model=litellm_model,
        temperature=temperature,
        timeout=timeout,
        max_tokens=max_tokens,
        reasoning_effort=effort,
        service_tier=service_tier.tier if service_tier is not None else None,
        feature=feature,
        label=label,
        call_id=call_id,
        attempt=attempt,
        repair=bool(repair),
        output_schema=output_schema,
        tools=tools,
        tool_choice=tool_choice,
    )
    request = WireRequest(
        kwargs={
            "model": litellm_model,
            "messages": messages,
            "tools": [definition.to_litellm() for definition in tools],
            **({"response_format": response_format} if response_format is not None else {}),
            **({"tool_choice": choice} if choice is not None else {}),
            **({"temperature": temperature} if temperature is not None else {}),
            **request_kwargs,
            **({"timeout": timeout} if timeout is not None else {}),
            **({"max_tokens": max_tokens} if max_tokens is not None else {}),
        },
        call=call,
        requests=requests,
    )
    async with GlobalRateLimiter.acquire_async(provider.name) as slot:
        response = await _send(request)
        tiers.served = response.service_tier
        slot.record_tokens(response.usage.debit())
        raise_for_finish(
            response.finish_reason,
            response.native_finish_reason,
            partial_text=response.text,
            model=litellm_model,
            max_tokens=max_tokens,
            usage=response.usage,
            cost=response.cost,
            include_truncation=False,
        )
    return (
        response.text,
        list[object](response.tool_calls),
        response.finish_reason,
        response.usage,
        response.cost,
        response.native_finish_reason,
    )


@dataclass
class _ToolCallFragments:
    """One streamed tool call, accumulated across chunks by its ``index``.

    LiteLLM's Anthropic and Gemini adapters both keep a *cumulative* index over
    a turn's tool calls, so the index is the join key: the id and the function
    name arrive once (usually on the fragment that opens the call) and the
    argument string arrives in one or more pieces that concatenate in order.
    """

    id: str | None = None
    name: str | None = None
    arguments: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _StreamedFunction:
    name: str | None
    arguments: str


@dataclass(frozen=True)
class _StreamedToolCall:
    """An assembled tool call in the attribute shape the parser narrows.

    :func:`~llmkit.calls._shared.parse_tool_calls` reads ``.id``,
    ``.function.name`` and ``.function.arguments`` off whatever the transport
    hands it, and rejects anything that is not a ``str`` as a malformed call.
    Assembling into this shape rather than a dict is what lets the streamed and
    buffered lanes share one parser — and keeps a call whose id or name never
    arrived an honest ``ToolArgumentError`` rather than a silent default.
    """

    id: str | None
    function: _StreamedFunction


@dataclass(frozen=True)
class StreamedToolTurn:
    """Everything but the prose from a streamed tool turn.

    The final item :func:`astream_tools` yields, after the last text delta:
    an async generator cannot ``return`` a value, so the assembled turn is a
    terminal *yield* of a distinct type. Mirrors what
    :func:`acompletion_tools` returns as a tuple.
    """

    raw_calls: list[object]
    stop_reason: str | None
    usage: WireUsage
    approximate_cost: float | None
    native_stop_reason: str | None = None


@dataclass(frozen=True)
class StreamedTextEnd:
    """What a plain text stream reported once its deltas ran out.

    The final item :func:`astream_text` yields: an async generator cannot
    ``return`` a value, so the stream's usage and cost are a terminal *yield*
    of a distinct type, as :class:`StreamedToolTurn` is for the tool lane.
    The caller records them and never passes this item on.
    """

    usage: WireUsage
    approximate_cost: float | None
    native_finish_reason: str | None = None
    finish_reason: str | None = None


def _chunk_tool_fragments(chunk: ModelResponseStream) -> tuple[WireToolFragment, ...]:
    """The first choice's tool-call deltas as :class:`WireToolFragment`\\ s.

    Deliberately total-getattr rather than typed: LiteLLM annotates
    ``Delta.tool_calls`` loosely and providers differ in which fields a given
    fragment carries (Gemini sends a complete argument JSON in one fragment;
    Anthropic and the OpenAI-compatible routes split it). Anything missing or
    empty is ``None`` rather than defaulted, so a call that never received an
    id or a name stays malformed for the parser to reject.
    """
    if not chunk.choices:
        return ()
    delta: Delta = chunk.choices[0].delta
    raw_calls = cast("object", getattr(delta, "tool_calls", None))
    if not isinstance(raw_calls, list):
        return ()
    fragments: list[WireToolFragment] = []
    for position, raw in enumerate(cast("list[object]", raw_calls)):
        index = getattr(raw, "index", None)
        function = getattr(raw, "function", None)
        fragments.append(
            WireToolFragment(
                # A provider that omits ``index`` on a single-call turn falls
                # back to the fragment's position within this chunk, which is
                # the same key for the common one-call case and never merges
                # two distinct calls.
                index=index if isinstance(index, int) else position,
                id=_str_or_none(getattr(raw, "id", None)) or None,
                name=_str_or_none(getattr(function, "name", None)) or None,
                arguments=_str_or_none(getattr(function, "arguments", None)) or None,
            )
        )
    return tuple(fragments)


def _absorb_tool_fragments(
    fragments: tuple[WireToolFragment, ...], accumulated: dict[int, _ToolCallFragments]
) -> None:
    """Merge one chunk's tool-call fragments into the per-index accumulator.

    The id and the name are kept from the first fragment that carries them;
    argument pieces concatenate in arrival order.
    """
    for piece in fragments:
        fragment = accumulated.setdefault(piece.index, _ToolCallFragments())
        if piece.id is not None and fragment.id is None:
            fragment.id = piece.id
        if piece.name is not None and fragment.name is None:
            fragment.name = piece.name
        if piece.arguments is not None:
            fragment.arguments.append(piece.arguments)


def _assemble_tool_calls(fragments: dict[int, _ToolCallFragments]) -> list[object]:
    """Close the accumulator into parser-shaped calls, in provider order."""
    return [
        _StreamedToolCall(
            id=fragment.id,
            function=_StreamedFunction(
                name=fragment.name,
                # A tool that takes no arguments streams no argument fragments
                # on some routes, where the buffered lane receives ``"{}"``.
                # Normalising here keeps the two lanes' parse results identical;
                # a *truncated* argument stream is not affected, since partial
                # JSON is non-empty and still fails to parse.
                arguments="".join(fragment.arguments) or "{}",
            ),
        )
        for _index, fragment in sorted(fragments.items())
    ]


def _chunk_finish_reason(chunk: ModelResponseStream) -> str | None:
    """The first choice's ``finish_reason``, or ``None`` on a choice-less frame."""
    if not chunk.choices:
        return None
    reason = cast("object", getattr(chunk.choices[0], "finish_reason", None))
    return reason if isinstance(reason, str) else None


async def astream_tools(
    prompt: str | Sequence[ChatMessage],
    tools: Sequence[ToolDefinition],
    *,
    repair: Sequence[ChatMessage] = (),
    tool_choice: ToolChoice | None,
    temperature: float | None,
    model: str | None,
    timeout: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    service_tier: ServiceTierRequest | None = None,
    provider: LLMProviderInterface | None = None,
    feature: str | None = None,
    label: str | None = None,
    call_id: str | None = None,
    attempt: int | None = None,
    requests: list[RequestSnapshot] | None = None,
    on_first_frame: Callable[[float], None] | None = None,
) -> AsyncGenerator[str | StreamedToolTurn]:
    """Stream a tool-enabled turn: text deltas, then one :class:`StreamedToolTurn`.

    The streaming sibling of :func:`acompletion_tools`, sharing its
    ``tool_choice`` guard (:func:`~llmkit.tools.guard_tool_choice`): on a route
    whose provider declares no ``tool_choice`` support, any value but ``"auto"``
    raises :class:`~llmkit.ToolChoiceUnsupportedError` before any request, so
    the streaming surface cannot silently accept what the buffered one rejects.
    The public call functions apply the same guard before their first attempt;
    this one is the backstop for direct transport callers.

    Like :func:`astream_text` this requests
    ``stream_options={"include_usage": True}``, so the turn's token usage
    reaches the terminal :class:`~llmkit.ToolCallResult`, the log record's
    ``usage`` field, and the TPM limiter's debit.

    The rate-limit slot is released **before** the terminal yield: a consumer
    parked on the assembled result (the idiomatic stopping point) is running
    its own tools, and holding a per-provider concurrency slot across that is
    exactly the deadlock the limiter exists to avoid.

    *on_first_frame*, when given, is called once with the
    :func:`time.monotonic` instant the first wire frame of any kind arrived:
    a role-only, reasoning, usage or tool-fragment frame counts, so the
    instant is the provider's, not the first text's. It is not called for a
    stream that received no frame.

    *repair* is appended after *prompt* on the wire, as on
    :func:`acompletion_tools`: the rejected round of an all-malformed previous
    attempt, which marks this request as a repair.
    """
    provider = provider if provider is not None else build_provider()
    guard_tool_choice(provider, tool_choice)
    effort = resolve_reasoning_effort(reasoning_effort, provider)
    request_kwargs = _completion_request_kwargs(provider, effort, model, service_tier)
    tiers = _attempt_service_tiers(service_tier)
    choice: object = tool_choice
    if isinstance(tool_choice, ToolName):
        choice = {"type": "function", "function": {"name": tool_choice.value}}
    litellm_model = provider.litellm_model(model)
    messages = [*wire_messages(prompt), *wire_messages(repair)]
    call = _call_context(
        "tool_stream",
        prompt,
        messages,
        provider,
        model=litellm_model,
        temperature=temperature,
        timeout=timeout,
        max_tokens=max_tokens,
        reasoning_effort=effort,
        service_tier=service_tier.tier if service_tier is not None else None,
        feature=feature,
        label=label,
        call_id=call_id,
        attempt=attempt,
        repair=bool(repair),
        tools=tools,
        tool_choice=tool_choice,
    )
    request = WireRequest(
        kwargs={
            "model": litellm_model,
            "messages": messages,
            "tools": [definition.to_litellm() for definition in tools],
            **({"tool_choice": choice} if choice is not None else {}),
            **({"temperature": temperature} if temperature is not None else {}),
            "stream": True,
            "stream_options": {"include_usage": True},
            **request_kwargs,
            **({"timeout": timeout} if timeout is not None else {}),
            **({"max_tokens": max_tokens} if max_tokens is not None else {}),
        },
        call=call,
        requests=requests,
    )
    fragments: dict[int, _ToolCallFragments] = {}
    transcript: list[str] = []
    stop_reason: str | None = None
    native_stop_reason: str | None = None
    usage: WireUsage | None = None
    cost: float | None = None
    async with GlobalRateLimiter.acquire_async(provider.name) as slot:
        async with aclosing(_stream(request)) as stream:
            first = True
            async for item in stream:
                if isinstance(item, WireStreamEnd):
                    # Usage on a frame wins; the stream's own accumulation is
                    # the fallback.
                    if usage is None:
                        usage = item.usage
                    if cost is None:
                        cost = item.cost
                    continue
                if first:
                    first = False
                    if on_first_frame is not None:
                        on_first_frame(time.monotonic())
                _absorb_tool_fragments(item.tool_fragments, fragments)
                if item.finish_reason is not None:
                    stop_reason = item.finish_reason
                if item.native_finish_reason is not None:
                    native_stop_reason = item.native_finish_reason
                if item.service_tier is not None:
                    tiers.served = item.service_tier
                # ``include_usage`` puts usage on a *final* frame that usually
                # carries no choices; keep the last frame that has any.
                if item.usage is not None:
                    usage = item.usage
                if item.cost is not None:
                    cost = item.cost
                if item.text:
                    transcript.append(item.text)
                    yield item.text
        usage = usage if usage is not None else WireUsage()
        slot.record_tokens(usage.debit())
        raise_for_finish(
            stop_reason,
            native_stop_reason,
            partial_text="".join(transcript) or None,
            model=litellm_model,
            max_tokens=max_tokens,
            usage=usage,
            cost=cost,
            include_truncation=False,
        )
    yield StreamedToolTurn(
        raw_calls=_assemble_tool_calls(fragments),
        stop_reason=stop_reason,
        native_stop_reason=native_stop_reason,
        usage=usage,
        approximate_cost=cost,
    )


async def astream_text(
    prompt: str | Sequence[ChatMessage],
    *,
    temperature: float | None,
    model: str | None,
    timeout: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    service_tier: ServiceTierRequest | None = None,
    provider: LLMProviderInterface | None = None,
    feature: str | None = None,
    label: str | None = None,
    call_id: str | None = None,
    attempt: int | None = None,
    requests: list[RequestSnapshot] | None = None,
    on_first_frame: Callable[[float], None] | None = None,
) -> AsyncGenerator[str | StreamedTextEnd]:
    """Stream plain-text deltas via LiteLLM, then one :class:`StreamedTextEnd`.

    Yields each chunk's textual delta as it arrives. The rate-limit slot
    is held while the deltas stream and released before the terminal item.
    Like :func:`astream_tools` this requests
    ``stream_options={"include_usage": True}``, so the provider's token usage
    and any cost LiteLLM stamps on a frame reach the terminal item, and the
    TPM limiter is debited with the reported total. ``provider`` is the
    provider this call runs on (``None`` builds the registered one).

    ``max_tokens`` caps the streamed completion length and ``reasoning_effort``
    controls provider thinking tokens — parity with the non-streaming text and
    structured paths. Each is only forwarded when set (``reasoning_effort``
    resolved against the provider's configured value when ``None``), so the
    default request is byte-identical to the prior stream call. ``temperature``
    is forwarded only when not ``None`` — a resolved ``None`` sends no
    ``temperature`` key at all (the provider's default sampling applies).

    When the provider reports ``finish_reason="length"`` — on a frame with
    text or a frame of its own — the stream still runs out normally, so its
    usage is debited, the slot released and the terminal item yielded, and
    then raises
    :class:`~llmkit.exceptions.OutputLimitError` carrying the yielded
    transcript as its partial text. Known provider failures and content filters
    raise owned errors after the transcript; unknown or missing reasons end normally.

    *on_first_frame* is as on :func:`astream_tools`: called once with the
    monotonic instant the first wire frame of any kind arrived.
    """
    provider = provider if provider is not None else build_provider()
    effort = resolve_reasoning_effort(reasoning_effort, provider)
    request_kwargs = _completion_request_kwargs(provider, effort, model, service_tier)
    tiers = _attempt_service_tiers(service_tier)
    litellm_model = provider.litellm_model(model)
    messages = wire_messages(prompt)
    call = _call_context(
        "text_stream",
        prompt,
        messages,
        provider,
        model=litellm_model,
        temperature=temperature,
        timeout=timeout,
        max_tokens=max_tokens,
        reasoning_effort=effort,
        service_tier=service_tier.tier if service_tier is not None else None,
        feature=feature,
        label=label,
        call_id=call_id,
        attempt=attempt,
    )
    request = WireRequest(
        kwargs={
            "model": litellm_model,
            "messages": messages,
            # Gate temperature like max_tokens / reasoning_effort: a
            # ``None`` resolved value sends no ``temperature`` key at all,
            # so the provider's default sampling applies. Identity check
            # keeps ``0.0`` a real, forwarded value.
            **({"temperature": temperature} if temperature is not None else {}),
            "stream": True,
            # Asked on every route, as the tool lane does: LiteLLM drops the
            # key where a route does not accept it (see
            # :mod:`llmkit.providers.cerebras`), and the usage frame carries
            # no text, so the yielded deltas are unchanged.
            "stream_options": {"include_usage": True},
            **request_kwargs,
            **({"timeout": timeout} if timeout is not None else {}),
            **({"max_tokens": max_tokens} if max_tokens is not None else {}),
        },
        call=call,
        requests=requests,
    )
    transcript: list[str] = []
    stop_reason: str | None = None
    native_stop_reason: str | None = None
    usage: WireUsage | None = None
    cost: float | None = None
    async with (
        GlobalRateLimiter.acquire_async(provider.name) as slot,
        aclosing(_stream(request)) as stream,
    ):
        first = True
        async for item in stream:
            if isinstance(item, WireStreamEnd):
                # Usage on a frame wins; the stream's own accumulation is the
                # fallback.
                if usage is None:
                    usage = item.usage
                if cost is None:
                    cost = item.cost
                continue
            if first:
                first = False
                if on_first_frame is not None:
                    on_first_frame(time.monotonic())
            # The stop reason can ride a frame with text, or a frame of its own.
            if item.finish_reason is not None:
                stop_reason = item.finish_reason
            if item.native_finish_reason is not None:
                native_stop_reason = item.native_finish_reason
            # Kept across frames: a provider may report it on one frame only.
            if item.service_tier is not None:
                tiers.served = item.service_tier
            # ``include_usage`` puts usage on a *final* frame that usually
            # carries no choices, and so no text; keep the last frame that has
            # any.
            if item.usage is not None:
                usage = item.usage
            if item.cost is not None:
                cost = item.cost
            if item.text:
                transcript.append(item.text)
                yield item.text
        usage = usage if usage is not None else WireUsage()
        # Debited before the slot is released, as the tool lane does.
        slot.record_tokens(usage.debit())
        raise_for_finish(
            stop_reason,
            native_stop_reason,
            partial_text="".join(transcript),
            model=litellm_model,
            max_tokens=max_tokens,
            usage=usage,
            cost=cost,
            include_truncation=False,
        )
    # The terminal item precedes a truncation's raise, so a truncated attempt
    # records the same counts its error reports.
    yield StreamedTextEnd(
        usage=usage,
        approximate_cost=cost,
        native_finish_reason=native_stop_reason,
        finish_reason=stop_reason,
    )
    # Raised only once the stream ran out on its own, so its usage is already
    # debited; the text it carries has already reached the consumer.
    raise_for_finish(
        stop_reason,
        native_stop_reason,
        partial_text="".join(transcript),
        model=litellm_model,
        max_tokens=max_tokens,
        usage=usage,
        cost=cost,
    )
