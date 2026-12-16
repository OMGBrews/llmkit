"""The streaming text family.

Owns what one streaming *attempt* is; the retry loop around it lives in
:func:`llmkit.retry.with_retries_stream`, because retrying a stream is a
different problem from retrying an awaitable and both loops belong together.

The record this family writes is honest about how the stream ended: a provider
error logs that error, a length truncation logs
:class:`~llmkit.OutputLimitError` over the partial transcript, and a consumer
that closes the stream mid-flight logs :data:`STREAM_ABANDONED_ERROR`.
Cancellation during a pull records ``CancelledError``. Each attempt keeps its
starting run and captures its own queue wait before yielding. Text duration
includes time between pulls. A cache replay keeps its starting run but has
no queue wait.

It reads the response cache, with the same key as a buffered text call, but
takes no part in the single flight: a stream's answer is complete only when its
consumer pulls the last chunk, so an identical caller waiting on it would wait
on a consumer that may never move. A hit replays the stored text as one chunk
outside the retry loop; a miss stores only a stream that ran to completion.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Generator, Sequence
from contextlib import aclosing
from datetime import UTC, datetime

from llmkit._snapshot import snapshot_prompt
from llmkit._types import ChatMessage, ReasoningEffort, ServiceTier, ServiceTierRequest
from llmkit.cache import LLMCacheEntry
from llmkit.cache.read_through import cached_entry, store_entry
from llmkit.calls._shared import (
    build_text_record,
    cache_and_key,
    error_text,
    failed_finish_reason,
    prepare_call,
    requested_tier,
    resolve_model_and_provider,
    token_usage_from_output_limit,
    token_usage_from_wire,
)
from llmkit.capture import record_call_async, submit_record_call
from llmkit.exceptions import FinishReasonError, OutputLimitDiagnostics, OutputLimitError
from llmkit.logging.record import RequestSnapshot
from llmkit.options import UNSET, LLMCallOptions, Unset
from llmkit.providers import LLMProviderInterface, Provider
from llmkit.rate_limiting import begin_queue_wait, current_queue_wait_ms
from llmkit.retry import (
    RetryPolicy,
    cache_hit_disposition,
    owned_retries_stream,
    retry_disposition,
)
from llmkit.run_scope import get_run_id
from llmkit.sync import iterate_sync
from llmkit.tools import TokenUsage

#: The ``error`` recorded when a stream's consumer closes it mid-flight.
#: Cancellation during a pull records ``CancelledError``. The verdict header
#: then reads ``# ERROR`` with this marker, so a truncated transcript is never
#: mistaken for one the model finished (a plain ``# ok`` over partial text).
STREAM_ABANDONED_ERROR = "Abandoned: stream closed by consumer before completion"


async def text_llm_call_stream(
    prompt: str | Sequence[ChatMessage],
    *,
    feature: str,
    label: str | None = None,
    temperature: float | None | Unset = UNSET,
    model: str | None | Unset = UNSET,
    max_tokens: int | None | Unset = UNSET,
    timeout: float | None | Unset = UNSET,
    reasoning_effort: ReasoningEffort | None | Unset = UNSET,
    service_tier: ServiceTier | None | Unset = UNSET,
    provider: LLMProviderInterface | Provider | None | Unset = UNSET,
    retry: RetryPolicy | Unset = UNSET,
    cache: bool | Unset = UNSET,
    options: LLMCallOptions | None = None,
) -> AsyncGenerator[str]:
    """Stream raw text from the LLM, logging the full transcript on completion.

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

    Yields each chunk's textual content as it arrives. Callers parse the
    accumulated text themselves — typically as in-progress JSON, when the
    prompt instructs the model to return JSON. One log record per attempt is
    handed to the configured log sink (see
    :func:`~llmkit.configure_llm_logging`) after the stream finishes, errors,
    or closes early. Early close records :data:`STREAM_ABANDONED_ERROR` over
    the partial transcript. Cancellation while awaiting the next chunk
    records ``CancelledError``.

    ``max_tokens`` caps the streamed completion length and
    ``reasoning_effort`` controls provider thinking tokens — parity with
    :func:`text_llm_call` and :func:`structured_llm_call`. Each is forwarded
    to the provider only when it resolves to a value (``reasoning_effort``
    resolved against the ``reasoning_effort`` of the provider the call runs on
    when ``None``) and is recorded on the call's
    :class:`~llmkit.logging.LLMCallRecord`. ``temperature`` follows the same
    rule: unset resolves to :data:`~llmkit.DEFAULT_TEMPERATURE` (``None``),
    and a resolved ``None`` forwards **no** ``temperature`` kwarg at all (the
    provider's default sampling applies).

    ``service_tier`` is the provider service tier to ask for (see
    :func:`structured_llm_call`): unset defers to ``options``, then to the
    ``service_tier`` of the provider the call runs on, and an explicit
    ``None`` asks for no tier. A tier the route cannot honour, or a
    ``service_tier`` in the provider's own ``completion_kwargs()``, raises
    :class:`~llmkit.ServiceTierUnsupportedError` at first iteration, before
    the response cache is read and before any request.

    The ``schema`` field in the log is the literal string ``"stream"``
    since there is no Pydantic schema applied here. The stream asks the
    provider for usage, so a stream that runs out — completed or truncated —
    records the provider's token counts as ``usage``. ``approximate_cost`` is
    the provider's reported cost or LiteLLM's estimate from its token counts;
    it is ``None`` when pricing is unavailable. An abandoned stream or a
    mid-stream error records no usage.

    ``retry`` is the transient-error budget (default-on; pass
    :data:`~llmkit.NO_RETRY` to opt out). A partially-consumed stream
    cannot be transparently restarted, so retry applies **only** to a
    transient failure that occurs *before the first chunk is yielded*:
    once any chunk has reached the caller, a mid-stream error propagates
    unretried. Each attempt is its own logged call.

    When the provider reports ``finish_reason="length"``, the stream yields
    every chunk it received and then raises
    :class:`~llmkit.OutputLimitError` from the iteration, so wrap the
    ``async for`` — not the call — to catch it. The text already yielded is
    the partial answer, also on ``exc.diagnostics.partial_text``; the log
    record keeps it as ``response`` and ``partial_text`` with the error, and
    nothing is cached. It is never retried by default, and a stream that has
    yielded text is never replayed, even when ``retry_on`` lists the type.

    ``cache`` is response-cache participation (see
    :func:`structured_llm_call`): unset defers to ``options``, then to
    ``True``; ``False`` bypasses lookup and store. With a cache configured, a
    request identical to one answered before — streamed or buffered, the two
    share a key — is replayed from the store as a **single chunk**, with no
    provider call, no rate-limiter slot and no retry loop, and logged with
    ``cache_hit=True`` and ``approximate_cost=0.0``. A stream is stored only
    when it runs to completion: one its consumer abandons, or one that raises
    (a length truncation included), stores nothing. A stream has no
    ``on_result`` hook, so outside an enclosing :func:`~llmkit.retry.with_retries` loop ``cache=False`` is how
    to ask for a fresh sample. Identical streams in flight at once each pay
    for their own answer — the single flight is the buffered calls' alone.

    ``options`` is the same opt-in :class:`LLMCallOptions` bundle the other
    call functions accept, with the same **config < options < explicit
    keyword** precedence (see :func:`structured_llm_call`); ``None`` leaves
    the flat-keyword path unchanged.
    """
    # First execution owns the baseline; transport and records get separate copies.
    prompt = snapshot_prompt(prompt)
    prepared = prepare_call(
        options,
        temperature=temperature,
        model=model,
        max_tokens=max_tokens,
        timeout=timeout,
        reasoning_effort=reasoning_effort,
        service_tier=service_tier,
        retry=retry,
        provider=provider,
        feature=feature,
        label=label,
        cache=cache,
    )
    args, provider, call_id, attempt_offset = prepared
    tag = label or feature
    # The same key a buffered text call computes, so either lane answers the
    # other. A pass re-run by an enclosing ``with_retries`` loop skips the
    # lookup (the host rejected the earlier answer), as ``run_cached`` does.
    participation = cache_and_key(prepared, prompt, output_schema=None)
    if participation is not None and attempt_offset == 0:
        started_at = datetime.now(UTC)
        start_t = time.monotonic()
        entry = await cached_entry(*participation)
        if entry is not None:
            # Inline rather than a helper generator: another generator layer
            # would need its own ``aclosing`` for the abandoned record to be
            # captured and submitted deterministically. The hit never touches the transport,
            # so it takes no slot and never calls ``begin_queue_wait``.
            run_id = get_run_id()
            submit_only = False
            error: str | None = None
            # The exception that ended the hit, for the record's ``retry``.
            failure: BaseException | None = None
            try:
                # A stored empty answer yields nothing, as a live empty stream
                # does; its hit is still recorded.
                if entry.response:
                    yield entry.response
            except GeneratorExit as exc:
                submit_only = True
                error = STREAM_ABANDONED_ERROR
                failure = exc
                raise
            except asyncio.CancelledError as exc:
                submit_only = True
                error = error_text(exc)
                failure = exc
                raise
            except BaseException as exc:
                # An ordinary error, or a ``KeyboardInterrupt`` / ``SystemExit``
                # raised inside the hit: recorded, never written as clean.
                error = error_text(exc)
                failure = exc
                raise
            finally:
                record = build_text_record(
                    queue_wait_ms=None,
                    run_id=run_id,
                    started_at=started_at,
                    feature=feature,
                    label=label,
                    prompt=prompt,
                    text=entry.response,
                    start_t=start_t,
                    temperature=args.temperature,
                    model=args.model,
                    provider=provider,
                    error=error,
                    approximate_cost=0.0,
                    schema="stream",
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    call_id=call_id,
                    attempt=attempt_offset + 1,
                    cache_hit=True,
                    source_call_id=entry.call_id,
                    requested_service_tier=requested_tier(args),
                    retry=cache_hit_disposition(failure, rejected=False),
                )
                # The same record-step split as ``_stream_once``, for the same
                # reason: never suspend during close or cancellation.
                if submit_only:
                    submit_record_call(record)
                else:
                    _ = await record_call_async(record)
            return
    # ``call_id`` and ``attempt_offset`` reach ``_stream_once`` as plain
    # parameters — NEVER a ContextVar: an async generator's body runs in its
    # *consumer's* context, so a ContextVar set here would leak the stream's
    # identity into the consumer's own llmkit calls between chunks. Nor is the
    # offset re-read from the retry scope per attempt: an abandoned stream's
    # record is written during cleanup, possibly from another task.

    def _attempt(attempt: int) -> AsyncGenerator[str]:
        return _stream_once(
            prompt,
            feature=feature,
            label=label,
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

    accumulated: list[str] = []
    # The retry loop itself lives in :mod:`llmkit.retry` beside the awaitable
    # one, so the two stay reviewable together; this surface owns only what one
    # attempt *is*. ``aclosing`` propagates an abandoning consumer's close down
    # to the attempt generator while these frames are still live, so the
    # abandoned-stream record is written deterministically rather than at GC.
    async with aclosing(
        owned_retries_stream(
            _attempt,
            policy=args.retry,
            label=tag,
            surface="text_llm_call_stream",
            # This frame — the ``async for`` below — sits between the warning
            # and the consumer, so the double-wrap warning needs one extra
            # level to name the caller's own line rather than this one.
            warn_stacklevel=3,
            owner=call_id,
        )
    ) as stream:
        async for chunk in stream:
            accumulated.append(chunk)
            yield chunk
    # Reached only when the stream ran out on its own: an abandoning consumer
    # raises ``GeneratorExit`` at the ``yield`` and a provider error
    # propagates, so neither stores. Retries happen only before the first
    # chunk, so *accumulated* holds the one attempt that answered.
    if participation is not None:
        resolved_model, provider_name = resolve_model_and_provider(args.model, provider)
        await store_entry(
            *participation,
            LLMCacheEntry(
                response="".join(accumulated),
                # The entry is a text answer; which lane produced it is the
                # record's concern, so a buffered call can serve it as well.
                schema="text",
                provider=provider_name,
                model=resolved_model,
                call_id=call_id,
            ),
        )


def text_llm_call_stream_sync(
    prompt: str | Sequence[ChatMessage],
    *,
    feature: str,
    label: str | None = None,
    temperature: float | None | Unset = UNSET,
    model: str | None | Unset = UNSET,
    max_tokens: int | None | Unset = UNSET,
    timeout: float | None | Unset = UNSET,
    reasoning_effort: ReasoningEffort | None | Unset = UNSET,
    service_tier: ServiceTier | None | Unset = UNSET,
    provider: LLMProviderInterface | Provider | None | Unset = UNSET,
    retry: RetryPolicy | Unset = UNSET,
    cache: bool | Unset = UNSET,
    options: LLMCallOptions | None = None,
) -> Generator[str]:
    """Synchronous form of :func:`text_llm_call_stream`.

    Same arguments, same chunks, same records, same retry and cache behavior as
    the async form: the returned generator drives the async stream one chunk
    per ``next()`` on llmkit's persistent sync loop (see
    :func:`~llmkit.sync.iterate_sync`), so no chunk is fetched before it is
    asked for. ``timeout`` bounds each wait for the next chunk, as on the async
    form; the sync bridge adds no whole-stream ceiling. It must be a finite
    nonnegative number (not bool), or ``None``; invalid values raise
    ``ValueError`` on first iteration before call admission. ``service_tier``
    resolves as on the async form, and an unsupported tier raises
    :class:`~llmkit.ServiceTierUnsupportedError` on first iteration.

    The caller's :mod:`contextvars` context is captured when this function is
    called, not when iteration starts, so enter :func:`~llmkit.capture_llm_records`
    or a run scope before calling it. Closing the generator, breaking out of a
    ``for`` loop over it, or dropping it records the abandonment exactly as
    closing the async stream does. Calling or iterating it on the sync loop's own
    thread raises :class:`RuntimeError`; async code should use the async form.
    """
    return iterate_sync(
        text_llm_call_stream(
            prompt,
            feature=feature,
            label=label,
            temperature=temperature,
            model=model,
            max_tokens=max_tokens,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            service_tier=service_tier,
            provider=provider,
            retry=retry,
            cache=cache,
            options=options,
        )
    )


async def _stream_once(
    prompt: str | Sequence[ChatMessage],
    *,
    feature: str,
    label: str | None,
    temperature: float | None,
    model: str | None,
    max_tokens: int | None,
    timeout: float | None,
    reasoning_effort: ReasoningEffort | None,
    service_tier: ServiceTierRequest | None,
    provider: LLMProviderInterface | None,
    call_id: str,
    attempt: int,
) -> AsyncGenerator[str]:
    """One streaming attempt: yield each chunk, log the transcript on close.

    The single-attempt core of :func:`text_llm_call_stream` — the retry
    loop there wraps this so each attempt writes its own log record (the
    one-attempt-one-log contract `capture_llm_log_paths` relies on). The
    record is honest about *how* the stream ended: a provider error logs
    that error, early close logs :data:`STREAM_ABANDONED_ERROR`, and
    cancellation logs ``CancelledError``; its ``retry`` says whether the call
    tried again or stopped there. ``call_id``/``attempt`` arrive as plain
    parameters (this is a module-level generator with no enclosing closure,
    and ContextVars set in a generator body leak into the consumer's
    context — see the caller).
    """
    # Function-local + module-bound; see :mod:`llmkit._litellm`.
    import llmkit._litellm as _litellm

    started_at = datetime.now(UTC)
    start_t = time.monotonic()
    # This runs at first ``__anext__`` — consumer context, like every other
    # line of this generator body — which is exactly where the transport's
    # acquire will stamp it, so reset/stamp/read stay coherent.
    run_id = get_run_id()
    begin_queue_wait()
    accumulated: list[str] = []
    error: str | None = None
    # The exception that ended this attempt, and whether it had yielded text
    # (as the retry loop counts it), for the record's ``retry``.
    failure: BaseException | None = None
    yielded_any = False
    diagnostics: OutputLimitDiagnostics | None = None
    partial_text: str | None = None
    native_finish_reason: str | None = None
    finish_reason: str | None = None
    usage: TokenUsage | None = None
    approximate_cost: float | None = None
    # What the transport actually sent, copied once, before the first yield:
    # until then every line here runs inside the consumer's first ``__anext__``,
    # the same context the funnel stamped. After a yield the consumer's own
    # llmkit calls may restamp that context, so it is never read again (see
    # :func:`llmkit._litellm.sent_temperature`).
    sent_temperature = temperature
    queue_wait_ms: float | None = None
    captured = False
    submit_only = False
    # When the provider's first wire frame of any kind arrived; the transport
    # reports it, because this loop sees only text and the terminal item.
    first_chunk_at: float | None = None

    def _first_frame(at: float) -> None:
        nonlocal first_chunk_at
        first_chunk_at = at

    requests: list[RequestSnapshot] = []
    _litellm.begin_sent_temperature()
    # Kept as a local: the adapter fills this instance in, so the record reads
    # it whatever context the ``finally`` below runs in.
    tiers = _litellm.begin_service_tiers()
    try:
        async for chunk in _litellm.astream_text(
            snapshot_prompt(prompt),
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
        ):
            if not captured:
                sent_temperature = _litellm.sent_temperature(temperature)
                queue_wait_ms = current_queue_wait_ms()
                captured = True
            if isinstance(chunk, _litellm.StreamedTextEnd):
                # Record data, never a delta: it stays out of the transcript.
                usage = token_usage_from_wire(chunk.usage)
                approximate_cost = chunk.approximate_cost
                native_finish_reason = chunk.native_finish_reason
                finish_reason = chunk.finish_reason
                continue
            if chunk:
                accumulated.append(chunk)
                yielded_any = True
                yield chunk
    except GeneratorExit as exc:
        submit_only = True
        error = STREAM_ABANDONED_ERROR
        failure = exc
        raise
    except asyncio.CancelledError as exc:
        submit_only = True
        error = error_text(exc)
        failure = exc
        raise
    except Exception as exc:
        error = error_text(exc)
        failure = exc
        finish_reason = failed_finish_reason(exc, finish_reason)
        if isinstance(exc, OutputLimitError):
            # Unlike the buffered lane, ``response`` keeps the transcript the
            # consumer already received; ``partial_text`` repeats it.
            diagnostics = exc.diagnostics
            usage = token_usage_from_output_limit(exc)
            native_finish_reason = exc.native_finish_reason
        elif isinstance(exc, FinishReasonError):
            partial_text = exc.partial_text
            native_finish_reason = exc.native_finish_reason
            usage = token_usage_from_wire(exc.usage)
        if isinstance(exc, OutputLimitError | FinishReasonError) and (
            exc.approximate_cost is not None
        ):
            # The attempt was paid for. A truncation already delivered its
            # cost on the end item; never overwrite a held cost with ``None``.
            approximate_cost = exc.approximate_cost
        raise
    except BaseException as exc:
        # Any other ``BaseException`` (a ``KeyboardInterrupt`` or
        # ``SystemExit`` raised inside the attempt) bypasses the clauses
        # above, so the ``finally`` would record the stream as one the model
        # finished. Recorded as the error it is, and re-raised untouched.
        error = error_text(exc)
        failure = exc
        raise
    finally:
        if not captured:
            # Nothing was yielded, so this is still the funnel's context.
            sent_temperature = _litellm.sent_temperature(temperature)
            queue_wait_ms = current_queue_wait_ms()
        record = build_text_record(
            queue_wait_ms=queue_wait_ms,
            run_id=run_id,
            started_at=started_at,
            feature=feature,
            label=label,
            prompt=prompt,
            text="".join(accumulated),
            start_t=start_t,
            temperature=sent_temperature,
            model=model,
            provider=provider,
            error=error,
            approximate_cost=approximate_cost,
            schema="stream",
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            call_id=call_id,
            attempt=attempt,
            usage=usage,
            output_limit=diagnostics,
            partial_text=partial_text,
            native_finish_reason=native_finish_reason,
            finish_reason=finish_reason,
            requests=requests,
            first_chunk_at=first_chunk_at,
            requested_service_tier=tiers.requested,
            served_service_tier=tiers.served,
            # An ordinary error surfaces only while the retry loop drives
            # this attempt, with its scope armed in this task.
            retry=retry_disposition(failure, call_id=call_id, yielded_any=yielded_any),
        )
        if submit_only:
            # Capture and submit without awaiting or running sink I/O while
            # GeneratorExit / cancellation unwinds. Delivery may finish later.
            submit_record_call(record)
        else:
            # Clean finish or provider error: wait only within the managed
            # delivery budget. Cancellation in progress skips that wait.
            _ = await record_call_async(record)
