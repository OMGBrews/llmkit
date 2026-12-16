"""The streaming tool-calling family: prose as it arrives, then the turn.

The tool lane returns a turn only once it is complete, which is correct for a
loop and wrong for a chat panel: assistant prose lands in paragraph-sized
blobs instead of token by token. This family streams that prose and still ends
at the same :class:`~llmkit.ToolCallResult` the buffered lane returns, so a
host's existing tool loop is unchanged from the result onward.

The yield type is a **union**, not a value plus a return: an async generator
cannot ``return`` a value, so the completed turn is the last thing yielded.
:class:`~llmkit.TextDeltaEvent` and :class:`~llmkit.ToolCallResult` are
distinct types precisely so the consumer discriminates on the type rather
than on position.

Two invariants this module owns, both easy to get subtly wrong:

* **The record is honest about how the stream ended.** Closing before the
  turn is assembled logs :data:`~llmkit.calls.STREAM_ABANDONED_ERROR`, exactly
  as the text stream does. Cancellation during a pull records ``CancelledError``.
  The attempt keeps its starting run and captures its queue wait before the
  first yield. The completion timestamp stops ``duration_ms`` at assembly and
  marks the turn successful even if the consumer stops at the result.
* **The rate-limit slot is released before the terminal yield** (in
  :func:`~llmkit._litellm.astream_tools`), because the consumer parked on the
  result is off running its tools.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from contextlib import aclosing
from datetime import UTC, datetime

from llmkit._snapshot import snapshot_data, snapshot_prompt, snapshot_tools
from llmkit._types import ChatMessage, ReasoningEffort, ServiceTier, ServiceTierRequest
from llmkit.calls._shared import (
    error_text,
    failed_finish_reason,
    parse_tool_calls,
    record_transport,
    rejected_arguments_text,
    resolve_call,
    resolve_model_and_provider,
    token_usage_from_output_limit,
    token_usage_from_wire,
    tool_repair_messages,
    tool_validation_budget,
    usage_log_dict,
)
from llmkit.calls.stream import STREAM_ABANDONED_ERROR
from llmkit.capture import record_call_async, submit_record_call
from llmkit.exceptions import (
    FinishReasonError,
    OutputLimitDiagnostics,
    OutputLimitError,
    ToolArgumentError,
)
from llmkit.logging import LLMCallRecord
from llmkit.logging.record import RequestSnapshot
from llmkit.options import UNSET, LLMCallOptions, Unset
from llmkit.providers import LLMProviderInterface, Provider, build_provider
from llmkit.rate_limiting import begin_queue_wait, current_queue_wait_ms
from llmkit.retry import (
    RetryPolicy,
    claim_logical_call,
    owned_retries_stream,
    retry_disposition,
)
from llmkit.run_scope import get_run_id
from llmkit.sync import iterate_sync
from llmkit.tools import (
    TextDeltaEvent,
    TokenUsage,
    ToolCallResult,
    ToolChoice,
    ToolDefinition,
    guard_tool_choice,
)

#: The ``schema`` a streamed tool turn records, distinct from the buffered
#: lane's ``"tools"`` and the text stream's ``"stream"`` so one ``grep`` over
#: the logs separates the three surfaces. Nothing branches on the value.
TOOL_STREAM_LOG_SCHEMA = "tools-stream"


async def tool_llm_call_stream(
    prompt: str | Sequence[ChatMessage],
    tools: Sequence[ToolDefinition],
    *,
    feature: str,
    label: str | None = None,
    tool_choice: ToolChoice | None = None,
    temperature: float | None | Unset = UNSET,
    model: str | None | Unset = UNSET,
    max_tokens: int | None | Unset = UNSET,
    timeout: float | None | Unset = UNSET,
    reasoning_effort: ReasoningEffort | None | Unset = UNSET,
    service_tier: ServiceTier | None | Unset = UNSET,
    provider: LLMProviderInterface | Provider | None | Unset = UNSET,
    retry: RetryPolicy | Unset = UNSET,
    options: LLMCallOptions | None = None,
) -> AsyncGenerator[TextDeltaEvent | ToolCallResult]:
    """Stream one tool-enabled turn: text deltas, then the completed result.

    ``timeout`` must be a finite nonnegative number (not bool), or ``None``;
    invalid values raise ``ValueError`` before call admission (at first
    iteration for streams). It is seconds for one provider round trip, a deadline llmkit
    enforces. For a stream it bounds opening the request, the wait for the
    first chunk and each later wait for the next chunk, never the stream's
    whole duration or your time between chunks. A breach raises
    ``TimeoutError``: before anything reached you it is retried as a fresh
    attempt, after that it ends the stream unretried. The value is forwarded
    to LiteLLM too; ``0.0`` is accepted and fires at the first wait. Unset or
    ``None`` sets no deadline and sends no timeout keyword, leaving LiteLLM's
    default in effect.

    Yields a :class:`~llmkit.TextDeltaEvent` per chunk of assistant prose as it
    arrives, and on a complete turn finally one :class:`~llmkit.ToolCallResult` — the same
    object :func:`~llmkit.tool_llm_call` returns, carrying ``text``,
    ``tool_calls``, ``invalid_calls``, ``stop_reason`` and ``usage``. The result
    is the **last** item, so a loop that stops there has the complete turn::

        async for event in tool_llm_call_stream(prompt, tools, feature="chat"):
            if isinstance(event, TextDeltaEvent):
                render(event.text)
            else:
                result = event  # the completed turn; the stream is done

    A truncated, filtered or failed turn raises after any text deltas,
    before parsing tool arguments, and yields no terminal result. Once a
    delta reached the consumer the stream is never replayed by retries.

    Takes the same ``tools`` / ``tool_choice`` surface as
    :func:`~llmkit.tool_llm_call`, and the same per-call keywords, with one
    deliberate absence: **no ``output_schema``.** Compose is rejected at the
    signature rather than at runtime, so the type checker enforces it. Use the
    portable two-step pattern (tool loop, then
    :func:`~llmkit.structured_llm_call`). Blocking code uses
    :func:`~llmkit.tool_llm_call_stream_sync`, which yields the same items.

    ``service_tier`` is the provider service tier to ask for (see
    :func:`~llmkit.structured_llm_call`): unset defers to ``options``, then to
    the ``service_tier`` of the provider the call runs on, and an explicit
    ``None`` asks for no tier. A tier the route cannot honour, or a
    ``service_tier`` in the provider's own ``completion_kwargs()``, raises
    :class:`~llmkit.ServiceTierUnsupportedError` at first iteration, before
    any request.

    One log record per attempt is handed to the configured sink, under the
    ``"tools-stream"`` schema, carrying the offered ``tools``, the returned
    ``tool_calls`` and the turn's ``usage`` — the streamed transport asks for
    ``stream_options={"include_usage": True}``, so a streamed tool turn keeps
    the usage the buffered lane records rather than logging nulls. A consumer
    that closes the stream before the result records
    :data:`~llmkit.calls.STREAM_ABANDONED_ERROR` over the partial transcript,
    while cancellation during a pull records ``CancelledError``. Taking the
    result and stopping is a completed call. Its duration excludes the
    consumer's subsequent tool work.

    ``retry`` is the transient-error budget, and it behaves as it does on the
    text stream: a partially-consumed stream cannot be transparently
    restarted, so a failure is retried only **before the first yielded item**.
    A round in which *every* requested tool call is malformed raises
    :class:`~llmkit.ToolArgumentError` (the same whole-round contract the
    buffered lane keeps). When the round streamed no prose, nothing has reached
    you yet, so it is re-asked on the validation allowance
    (``validation_max_attempts``, within the ``max_attempts`` ceiling) exactly
    as the buffered lane re-asks it: the retry carries the rejected calls and
    their errors so the model can correct them. ``ToolArgumentError`` is always
    part of that allowance, whatever ``validation_retry_on`` lists; opt out
    with ``validation_max_attempts=1``, ``max_attempts=1`` or ``NO_RETRY``. A
    round that streamed any prose first raises unretried, because those deltas
    were already yielded. A round in which only *some* calls are malformed
    keeps the good ones on ``tool_calls`` and reports the rest on
    ``invalid_calls``, exactly as the buffered lane does. No tool executes in
    either case: llmkit never runs your tools.
    """
    # First execution owns the baseline; transport and records get separate copies.
    prompt = snapshot_prompt(prompt)
    tools = snapshot_tools(tools)
    args, provider = resolve_call(
        options,
        temperature=temperature,
        model=model,
        max_tokens=max_tokens,
        timeout=timeout,
        reasoning_effort=reasoning_effort,
        service_tier=service_tier,
        retry=retry,
        provider=provider,
    )
    # Before the claim and the retry loop, so a route that cannot honour the
    # choice refuses it once, unlogged, and counts no attempt in an outer
    # with_retries. With no provider (the registered config would not build)
    # the transport raises that build error inside the attempt instead.
    if provider is not None:
        guard_tool_choice(provider, tool_choice)
    call_id, attempt_offset = claim_logical_call(feature, label)
    tag = label or feature
    # ``call_id`` and ``attempt_offset`` reach ``_stream_tools_once`` as plain
    # parameters — NEVER a ContextVar, for the reasons ``calls/stream.py``
    # spells out: an async generator's body runs in its *consumer's* context,
    # so the stream's identity would leak into the consumer's own llmkit calls
    # between chunks.
    #
    # The rejected round of an all-malformed attempt, fed to the next attempt
    # as the buffered lane does. Only a received round replaces it: a transport
    # failure before the terminal item leaves the previous round in place.
    repair: list[ChatMessage] = []

    def _set_repair(messages: list[ChatMessage]) -> None:
        nonlocal repair
        repair = messages

    def _attempt(attempt: int) -> AsyncGenerator[TextDeltaEvent | ToolCallResult]:
        return _stream_tools_once(
            prompt,
            tools,
            repair=repair,
            on_repair=_set_repair,
            feature=feature,
            label=label,
            tool_choice=tool_choice,
            temperature=args.temperature,
            model=args.model,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            reasoning_effort=args.reasoning_effort,
            service_tier=args.tier_request,
            provider=provider,
            call_id=call_id,
            attempt=attempt_offset + attempt,
        )

    # ``with_retries_stream`` is generic in the yield type, so the union flows
    # through unchanged. ``aclosing`` propagates an abandoning consumer's close
    # down to the attempt generator while these frames are still live, so the
    # record is written deterministically rather than at GC.
    async with aclosing(
        owned_retries_stream(
            _attempt,
            # The buffered lane's tool-argument allowance. Only a round that
            # yielded nothing can use it: the loop refuses to retry after any
            # yield, so a round that streamed prose first still raises.
            policy=dataclasses.replace(
                args.retry, validation_retry_on=tool_validation_budget(args.retry)
            ),
            label=tag,
            surface="tool_llm_call_stream",
            # This frame's ``async for`` sits between the double-wrap warning
            # and the consumer, so the warning needs one extra level to name
            # the caller's own line rather than this one.
            warn_stacklevel=3,
            owner=call_id,
        )
    ) as stream:
        async for event in stream:
            yield event


def tool_llm_call_stream_sync(
    prompt: str | Sequence[ChatMessage],
    tools: Sequence[ToolDefinition],
    *,
    feature: str,
    label: str | None = None,
    tool_choice: ToolChoice | None = None,
    temperature: float | None | Unset = UNSET,
    model: str | None | Unset = UNSET,
    max_tokens: int | None | Unset = UNSET,
    timeout: float | None | Unset = UNSET,
    reasoning_effort: ReasoningEffort | None | Unset = UNSET,
    service_tier: ServiceTier | None | Unset = UNSET,
    provider: LLMProviderInterface | Provider | None | Unset = UNSET,
    retry: RetryPolicy | Unset = UNSET,
    options: LLMCallOptions | None = None,
) -> Generator[TextDeltaEvent | ToolCallResult]:
    """Synchronous form of :func:`tool_llm_call_stream`.

    Same arguments, same items, same records and retry behavior as the async
    form: text deltas one per ``next()``, then the completed
    :class:`~llmkit.ToolCallResult` as the last item. The returned generator
    drives the async stream on llmkit's persistent sync loop (see
    :func:`~llmkit.sync.iterate_sync`), so no item is fetched before it is
    asked for. ``timeout`` bounds each wait for the next chunk, as on the async
    form; the sync bridge adds no whole-stream ceiling. It must be a finite
    nonnegative number (not bool), or ``None``; invalid values raise
    ``ValueError`` on first iteration before call admission. ``service_tier``
    resolves as on the async form, and an unsupported tier raises
    :class:`~llmkit.ServiceTierUnsupportedError` on first iteration.

    The caller's :mod:`contextvars` context is captured when this function is
    called, not when iteration starts. Closing the generator, breaking out of a
    ``for`` loop over it, or dropping it before the result records the
    abandonment exactly as the async stream does; stopping at the result is a
    completed call. Calling or iterating it on the sync loop's own thread raises
    :class:`RuntimeError`; async code should use the async form.
    """
    return iterate_sync(
        tool_llm_call_stream(
            prompt,
            tools,
            feature=feature,
            label=label,
            tool_choice=tool_choice,
            temperature=temperature,
            model=model,
            max_tokens=max_tokens,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            service_tier=service_tier,
            provider=provider,
            retry=retry,
            options=options,
        )
    )


async def _stream_tools_once(
    prompt: str | Sequence[ChatMessage],
    tools: Sequence[ToolDefinition],
    *,
    repair: Sequence[ChatMessage],
    on_repair: Callable[[list[ChatMessage]], None],
    feature: str,
    label: str | None,
    tool_choice: ToolChoice | None,
    temperature: float | None,
    model: str | None,
    max_tokens: int | None,
    timeout: float | None,
    reasoning_effort: ReasoningEffort | None,
    service_tier: ServiceTierRequest | None,
    provider: LLMProviderInterface | None,
    call_id: str,
    attempt: int,
) -> AsyncGenerator[TextDeltaEvent | ToolCallResult]:
    """One streaming tool attempt: yield deltas, assemble the turn, log it.

    The single-attempt core of :func:`tool_llm_call_stream`, so each attempt
    writes its own record (the one-attempt-one-log contract
    ``capture_llm_log_paths`` relies on). ``call_id``/``attempt`` arrive as
    plain parameters for the ContextVar reason the caller documents.

    *repair* is the previous attempt's rejected round, appended after the
    prompt; *on_repair* receives this attempt's replacement once its terminal
    item arrives (empty unless every call in it was malformed).
    """
    # Function-local + module-bound; see :mod:`llmkit._litellm`.
    import llmkit._litellm as _litellm

    started_at = datetime.now(UTC)
    start_t = time.monotonic()
    # First ``__anext__`` runs here, in the consumer's context — the same place
    # the transport's acquire stamps the wait, so reset/stamp/read stay
    # coherent. See ``calls/stream.py``.
    run_id = get_run_id()
    begin_queue_wait()
    definitions = {definition.name: definition for definition in tools}
    accumulated: list[str] = []
    result: ToolCallResult | None = None
    cost: float | None = None
    error: str | None = None
    # The exception that ended this attempt as a failure, and whether it had
    # yielded anything (as the retry loop counts it), for the record's ``retry``.
    failure: BaseException | None = None
    yielded_any = False
    diagnostics: OutputLimitDiagnostics | None = None
    partial_text: str | None = None
    native_finish_reason: str | None = None
    finish_reason: str | None = None
    usage: TokenUsage | None = None
    # The latch that separates "abandoned mid-flight" from "took the result and
    # stopped". Set *before* the terminal yield, because that is where an
    # idiomatic consumer's ``break`` throws ``GeneratorExit`` into this frame.
    completed_at: float | None = None
    # What the transport actually sent, copied once, before the first yield:
    # until then every line here runs inside the consumer's first ``__anext__``,
    # the same context the funnel stamped. After a yield the consumer's own
    # llmkit calls may restamp that context, so it is never read again (see
    # :func:`llmkit._litellm.sent_temperature`).
    sent_temperature = temperature
    queue_wait_ms: float | None = None
    captured = False
    submit_only = False
    # When the provider's first wire frame of any kind arrived, reported by the
    # transport: a tool-only round yields nothing here until it is assembled.
    first_chunk_at: float | None = None

    def _first_frame(at: float) -> None:
        nonlocal first_chunk_at
        first_chunk_at = at

    requests: list[RequestSnapshot] = []
    _litellm.begin_sent_temperature()
    # Kept as a local: the adapter fills this instance in (see ``calls/stream.py``).
    tiers = _litellm.begin_service_tiers()
    try:
        async with aclosing(
            _litellm.astream_tools(
                snapshot_prompt(prompt),
                snapshot_tools(tools),
                repair=snapshot_data(repair),
                tool_choice=tool_choice,
                requests=requests,
                temperature=temperature,
                model=model,
                max_tokens=max_tokens,
                timeout=timeout,
                reasoning_effort=reasoning_effort,
                service_tier=service_tier,
                provider=provider,
                feature=feature,
                label=label,
                call_id=call_id,
                attempt=attempt,
                on_first_frame=_first_frame,
            )
        ) as transport:
            async for item in transport:
                if not captured:
                    sent_temperature = _litellm.sent_temperature(temperature)
                    queue_wait_ms = current_queue_wait_ms()
                    captured = True
                if isinstance(item, str):
                    accumulated.append(item)
                    yielded_any = True
                    yield TextDeltaEvent(item)
                    continue
                # The terminal transport item: the turn is assembled here, so
                # a parse failure is raised before anything is recorded as a
                # clean turn. A received round replaces the repair history
                # before parsing, as on the buffered lane; only an
                # all-malformed round sets a new one.
                on_repair([])
                cost = item.approximate_cost
                native_finish_reason = item.native_stop_reason
                finish_reason = item.stop_reason
                usage = token_usage_from_wire(item.usage)
                _litellm.raise_for_finish(
                    item.stop_reason,
                    native_finish_reason,
                    partial_text="".join(accumulated) or None,
                    model=(provider or build_provider()).litellm_model(model),
                    max_tokens=max_tokens,
                    usage=item.usage,
                    cost=item.approximate_cost,
                )
                try:
                    parsed_calls, invalid_calls = parse_tool_calls(item.raw_calls, definitions)
                except ToolArgumentError as exc:
                    on_repair(tool_repair_messages(exc.round_errors, list(definitions)))
                    raise
                cost = item.approximate_cost
                result = ToolCallResult(
                    "".join(accumulated) or None,
                    parsed_calls,
                    item.stop_reason,
                    token_usage_from_wire(item.usage),
                    invalid_calls,
                    native_finish_reason,
                )
                completed_at = time.monotonic()
                yielded_any = True
                yield result
    except GeneratorExit as exc:
        if completed_at is None:
            submit_only = True
            error = STREAM_ABANDONED_ERROR
            failure = exc
        raise
    except asyncio.CancelledError as exc:
        if completed_at is None:
            submit_only = True
            error = error_text(exc)
            failure = exc
        raise
    except Exception as exc:
        error = error_text(exc)
        failure = exc
        finish_reason = failed_finish_reason(exc, finish_reason)
        if isinstance(exc, OutputLimitError):
            diagnostics = exc.diagnostics
            usage = token_usage_from_output_limit(exc)
        elif isinstance(exc, FinishReasonError):
            partial_text = exc.partial_text
            native_finish_reason = exc.native_finish_reason
            usage = token_usage_from_wire(exc.usage)
        if isinstance(exc, OutputLimitError | FinishReasonError) and (
            exc.approximate_cost is not None
        ):
            # The attempt was paid for; a cost already held from the terminal
            # item is never overwritten with ``None``.
            cost = exc.approximate_cost
        if isinstance(exc, ToolArgumentError):
            partial_text = rejected_arguments_text(exc)
        raise
    except BaseException as exc:
        # Any other ``BaseException`` (a ``KeyboardInterrupt`` or
        # ``SystemExit`` raised inside the attempt) bypasses the clauses
        # above, so the ``finally`` would record the turn as a clean one.
        # Recorded as the error it is, and re-raised untouched.
        error = error_text(exc)
        failure = exc
        raise
    finally:
        if not captured:
            # Nothing was yielded, so this is still the funnel's context.
            sent_temperature = _litellm.sent_temperature(temperature)
            queue_wait_ms = current_queue_wait_ms()
        resolved_model, resolved_provider = resolve_model_and_provider(model, provider)
        end_t = completed_at if completed_at is not None else time.monotonic()
        record = LLMCallRecord(
            started_at=started_at,
            feature=feature,
            label=label,
            model=resolved_model,
            provider=resolved_provider,
            temperature=sent_temperature,
            duration_ms=(end_t - start_t) * 1000,
            schema=TOOL_STREAM_LOG_SCHEMA,
            prompt=snapshot_prompt(prompt),
            requests=snapshot_data(requests),
            # The partial transcript on an abandoned turn, the full result
            # otherwise — the same "say what actually happened" rule the text
            # stream follows.
            response=(
                result.to_log_dict()
                if result is not None
                else {"text": "".join(accumulated) or None, "tool_calls": []}
            ),
            error=error,
            approximate_cost=cost,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            call_id=call_id,
            attempt=attempt,
            queue_wait_ms=queue_wait_ms,
            run_id=run_id,
            tools=snapshot_data([definition.to_litellm() for definition in tools]),
            tool_calls=[call.to_wire() for call in result.tool_calls]
            if result is not None
            else None,
            usage=usage_log_dict(result.usage if result is not None else usage),
            output_limit=diagnostics.to_log_dict() if diagnostics is not None else None,
            partial_text=diagnostics.partial_text if diagnostics is not None else partial_text,
            native_finish_reason=native_finish_reason,
            requested_service_tier=tiers.requested,
            served_service_tier=tiers.served,
            transport=record_transport(),
            finish_reason=finish_reason,
            first_chunk_ms=(
                (first_chunk_at - start_t) * 1000 if first_chunk_at is not None else None
            ),
            # An ordinary error surfaces only while the retry loop drives this
            # attempt, with its scope armed in this task.
            retry=retry_disposition(failure, call_id=call_id, yielded_any=yielded_any),
        )
        if submit_only:
            # Capture and submit without awaiting or running sink I/O while
            # GeneratorExit / cancellation unwinds. Delivery may finish later.
            submit_record_call(record)
        else:
            _ = await record_call_async(record)
