"""The structured-output call family: a validated Pydantic instance back.

The only family that dumps its parsed response for the log, and the only one
whose ``on_result`` rejection is charged to the validation budget as a
schema failure would be.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import cast

from pydantic import BaseModel, JsonValue

from llmkit._diagnostics import report
from llmkit._snapshot import snapshot_data, snapshot_prompt
from llmkit._types import ChatMessage, ReasoningEffort, ServiceTier
from llmkit.calls._shared import (
    error_text,
    failed_finish_reason,
    fallback_log_dump,
    guard_output_schema,
    logger,
    prepare_call,
    record_transport,
    requested_tier,
    resolve_model_and_provider,
    result_validation_budget,
    run_cached,
    run_on_result,
    run_with_policy,
    token_usage_from_output_limit,
    token_usage_from_wire,
    usage_log_dict,
)
from llmkit.capture import record_call_async
from llmkit.exceptions import (
    FinishReasonError,
    OutputLimitDiagnostics,
    OutputLimitError,
    StructuredOutputError,
    underlying_provider_error,
)
from llmkit.logging import LLMCallRecord
from llmkit.logging.record import RequestSnapshot
from llmkit.options import UNSET, LLMCallOptions, Unset
from llmkit.providers import LLMProviderInterface, Provider
from llmkit.rate_limiting import begin_queue_wait, current_queue_wait_ms
from llmkit.retry import RetryDisposition, RetryPolicy, retry_disposition
from llmkit.run_scope import get_run_id
from llmkit.sync import run_sync
from llmkit.tools import TokenUsage


async def structured_llm_call[T: BaseModel](
    prompt: str | Sequence[ChatMessage],
    output_schema: type[T],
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
    schema_repairs: int | Unset = UNSET,
    on_result: Callable[[T], Awaitable[None] | None] | None = None,
    options: LLMCallOptions | None = None,
) -> T:
    """Call LLM with structured output parsing.

    Args:
        prompt: Either a plain string (sent as-is) or a list of
            :class:`~llmkit.Message` dicts
            (``[{"role": "system", "content": "..."}, ...]``); a message's
            ``content`` may be a plain string or a list of content-part dicts
            for multimodal input.
        output_schema: Pydantic model class the LLM response is parsed
            into, via ``instructor`` pinned to the provider's structured-output
            mode, and validated once in pydantic's strict JSON mode. A schema
            that is not a ``BaseModel`` subclass, or that declares an
            instructor async validator, raises
            :class:`~llmkit.UnsupportedSchemaError` before any request.
        feature: Caller feature name (e.g. ``"summarization"``,
            ``"extraction"``, ``"classification"``, ``"multi_field"``,
            ``"schema"``). Embedded in the log filename and YAML body.
            **Required on purpose** — a telemetry forcing function that
            scopes the per-call logs; it is *not* part of
            :class:`LLMCallOptions` so it cannot be defaulted-away.
        label: Optional finer-grained identifier (e.g. ``"risk_register"``);
            used in the log filename.
        temperature: Sampling temperature passed to the LLM provider.
            When neither this keyword nor ``options`` supplies a value it
            resolves to :data:`~llmkit.DEFAULT_TEMPERATURE` (``None``): no
            ``temperature`` kwarg is forwarded and the provider's default
            sampling applies. An explicit ``None`` does the same. An explicit
            number is forwarded; where LiteLLM or the provider refuses it as
            unsupported for the model (GPT-5 models with reasoning active,
            Claude 5.5-era models, Google's upcoming Gemini models), the
            request is re-issued once without it and the call record shows
            ``None``.
        model: Optional model override. Unset defers to ``options``, then
            to the default model of the provider the call runs on (the
            registered one, or ``provider=``), as does an explicit ``None``.
        timeout: A finite nonnegative number (not bool), or ``None``; invalid
            values raise ``ValueError`` before call admission. Seconds for
            one provider round trip, a deadline llmkit
            enforces: a round trip still waiting at it is cut off with a
            ``TimeoutError``, which the default retry policy retries with a
            fresh deadline. The value is forwarded to LiteLLM too. ``0.0`` is
            accepted and fires at the first wait. Unset or ``None`` sets no
            deadline and sends no timeout keyword, leaving LiteLLM's default
            in effect.
        max_tokens: Optional cap on the completion length, forwarded to the
            provider when set (no cap when it resolves to ``None`` —
            byte-identical to the prior request). Parity with
            :func:`text_llm_call`.
        reasoning_effort: Optional per-call override of the provider's
            reasoning/thinking effort (``"disable" | "lowest" | "low" |
            "medium" | "high"``; provider-native values are also accepted). Unset defers
            to ``options``, then to the ``reasoning_effort`` of the provider
            the call runs on: the one built from
            :class:`~llmkit.LLMClientConfig`, or the ``provider=`` instance
            when one is passed. An explicit value wins for this call.
            ``"lowest"`` keeps Gemini thinking to its minimum so it doesn't
            consume the ``max_tokens`` budget; ``"disable"`` turns thinking off
            or raises before transport on a model that cannot stop thinking.
        service_tier: Optional provider service tier to ask for (see
            :data:`~llmkit.ServiceTier`): ``"default"``, ``"flex"`` or
            ``"priority"``, or a provider's own tier name. Unset defers to
            ``options``, then to the ``service_tier`` of the provider the call
            runs on (the one built from :class:`~llmkit.LLMClientConfig`, or a
            ``provider=`` instance built with :func:`~llmkit.make_provider`; a
            :class:`~llmkit.Provider` member carries none). An explicit
            ``None`` asks for no tier, even when the provider has one
            configured. A value that is not a non-empty string or ``None``
            raises ``ValueError``; a tier the provider and model cannot honour,
            or a ``service_tier`` in the provider's own ``completion_kwargs()``,
            raises :class:`~llmkit.ServiceTierUnsupportedError`. Both are raised
            before the response cache is read and before any request. The
            tier is not part of the cache key.
        provider: Optional provider for this call: a
            :class:`~llmkit.Provider` member, built for the call from the
            provider's environment variables, or an instance built with
            :func:`~llmkit.make_provider` when the call needs its own key or
            model. A plain string raises ``TypeError`` naming the member, and
            a member that cannot be built (a missing key or extra) raises
            that error, both before the first attempt. Unset defers to ``options``,
            then to the provider registered with
            :func:`~llmkit.configure_llm_client`. Passing one switches this
            call's provider the way ``model=`` switches its model, without
            touching the registration, so one program can send calls to
            several providers. The log records the provider that actually
            ran.
        retry: Transient-error retry budget applied to this call. Resolves
            to :data:`~llmkit.DEFAULT_RETRY_POLICY` (retry the curated
            transport and validation subsets with full-jitter backoff) when
            neither this keyword nor ``options`` supplies one. Pass
            :data:`~llmkit.NO_RETRY` to opt out, or a custom
            :class:`~llmkit.RetryPolicy` to tune the budget. Each attempt is
            its own logged call; this layer stays separate from instructor's
            in-call schema-repair budget.
        cache: Whether this call reads and writes the response cache
            configured with :func:`~llmkit.configure_llm_cache` (a no-op when
            none is). Unset defers to ``options``, then to ``True``. ``False``
            bypasses lookup, request coalescing and store — pass it when
            re-sending the same prompt to get a different sample, since a
            cache returns the first sample of an identical request.
        schema_repairs: How many in-call schema-repair re-asks instructor may
            make within one outer attempt after the answer fails to parse,
            each feeding the failed answer and its errors back to the model.
            Unset defers to ``options``, then to
            :data:`~llmkit.DEFAULT_SCHEMA_REPAIRS` (one), so a persistently
            malformed answer costs ``schema_repairs + 1`` provider sends per
            outer attempt. ``0`` sends once per outer attempt; it does not
            disable validation, and a failed parse still draws on ``retry``'s
            validation allowance. Only a genuine parse failure is re-asked: a
            truncated completion, a transport and a permanent provider error
            fail fast under every allowance. Anything but a non-negative ``int``
            (a ``bool``, a float, a negative value) raises ``ValueError``,
            before any request. The rate limiter charges one request per outer attempt
            whatever the allowance, and the response cache does not key on
            it, so a cached answer is returned whatever is set here.
        on_result: Optional semantic-validation hook. Called with the parsed
            result of each attempt; raise
            :class:`~llmkit.ResultValidationError` from it to **reject** a
            result that parsed cleanly but is semantically wrong (an empty
            register, an unresolved citation, a total that doesn't reconcile)
            and re-roll the call. The re-roll is charged against the *validation*
            allowance (at most ``retry.validation_max_attempts - 1`` retries),
            exactly like a schema failure, within the overall ``max_attempts``
            ceiling; on exhaustion the last
            :class:`~llmkit.ResultValidationError` propagates. ``None`` (the
            default) leaves the call unchanged. Folds an
            LLM-then-validate-then-re-roll loop the caller would otherwise
            hand-roll into the call itself. A cached answer is passed through it
            too, and a rejection makes that answer a miss for this call. An
            ``async def`` hook is awaited. A hook must return ``None``: any
            other return value raises :class:`TypeError`, so a hook written as
            a predicate cannot accept every result silently.
        options: Optional :class:`LLMCallOptions` supplying any of
            ``temperature``/``model``/``max_tokens``/``reasoning_effort``/
            ``service_tier``/``retry``/``provider``/``cache``/``timeout``/
            ``schema_repairs`` once for
            reuse across many calls.
            Precedence is **config < options < explicit keyword**, exactly:
            every mergeable keyword above defaults to :data:`~llmkit.UNSET`,
            so any keyword you pass — including ``None``, including a value
            equal to the documented default — overrides the matching
            ``options`` field. An unset ``options`` field defers to the
            config, and ``options=None`` (the default) leaves the
            flat-keyword path unchanged.

    Returns:
        An instance of exactly *output_schema*, validated once from the
        answer text, either the provider's or the response cache's copy of an
        identical request's answer text.

    Raises:
        StructuredOutputError: The answer still failed validation after
            instructor's in-call repair re-asks (``schema_repairs``) and the
            validation budget; it carries
            the raw answer and pydantic's field errors.
        OutputLimitError: The completion was cut off by the output-token
            limit; never retried by default.
        UnsupportedSchemaError: *output_schema* is not a plain pydantic
            model this call can validate (see ``output_schema``); raised
            before any request.
        TypeError: ``on_result`` returned a value other than ``None``.
        Exception: Any other exception from the LLM provider — transient
            ones (``LLM_RECOVERABLE_ERRORS``) are retried per *retry* first,
            then re-raised on exhaustion; non-transient ones propagate
            immediately. The log is still written on every attempt with the
            error recorded, and its ``retry`` key says whether the call tried
            again or stopped there (see
            :attr:`~llmkit.logging.LLMCallRecord.retry`).
    """
    # First execution owns the baseline; transport and records get separate copies.
    prompt = snapshot_prompt(prompt)
    guard_output_schema(output_schema)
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
        schema_repairs=schema_repairs,
    )
    args, provider, call_id, attempt_offset = prepared
    attempt_count = 0
    # The validated text of the answer this call returns, which the response
    # cache stores; set only once ``on_result`` accepted it, so a hook that
    # mutates the instance cannot change what is stored.
    accepted_text: str | None = None

    async def _attempt() -> T:
        # Function-local so ``import llmkit`` never pays litellm's import
        # cost, and module-object-bound so a test patch installed after
        # import is still seen (see :mod:`llmkit._litellm`).
        import llmkit._litellm as _litellm

        nonlocal attempt_count, accepted_text
        attempt_count += 1
        attempt = attempt_offset + attempt_count
        begin_queue_wait()
        started_at = datetime.now(UTC)
        start_t = time.monotonic()
        response: T | None = None
        cost: float | None = None
        usage: TokenUsage | None = None
        error: str | None = None
        # The exception this attempt raised, for the record's ``retry``.
        failure: BaseException | None = None
        diagnostics: OutputLimitDiagnostics | None = None
        partial_text: str | None = None
        native_finish_reason: str | None = None
        finish_reason: str | None = None
        # What the transport actually sent, copied right after its await (see
        # :func:`llmkit._litellm.sent_temperature`); the caller's value until then.
        sent_temperature = args.temperature
        requests: list[RequestSnapshot] = []
        _litellm.begin_sent_temperature()
        tiers = _litellm.begin_service_tiers()
        try:
            (
                response,
                cost,
                counts,
                text,
                native_finish_reason,
                finish_reason,
            ) = await _litellm.acompletion_structured(
                snapshot_prompt(prompt),
                output_schema,
                requests=requests,
                temperature=args.temperature,
                model=args.model,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                reasoning_effort=args.reasoning_effort,
                service_tier=args.tier_request,
                provider=provider,
                feature=feature,
                label=label,
                call_id=call_id,
                attempt=attempt,
                schema_repairs=args.schema_repairs,
            )
            sent_temperature = _litellm.sent_temperature(args.temperature)
            usage = token_usage_from_wire(counts)
            if on_result is not None:
                # A raise (ResultValidationError) rejects this result and
                # re-rolls within the validation budget; the attempt is still
                # logged below with both the rejected response and the error.
                await run_on_result(on_result, response)
            accepted_text = text
            return response
        except Exception as exc:
            # instructor can raise after a completion returned (a truncation),
            # in which case the funnel already stamped what it sent.
            sent_temperature = _litellm.sent_temperature(sent_temperature)
            # instructor wraps a transport or permanent failure that escapes
            # its in-call loop in ``InstructorRetryException``; the record
            # names the underlying error, as the other lanes do, the way the
            # retry layer classifies it.
            error = error_text(underlying_provider_error(exc))
            failure = exc
            finish_reason = failed_finish_reason(exc, finish_reason)
            if isinstance(exc, OutputLimitError):
                # ``None`` for a directly constructed error: no fields logged.
                diagnostics = exc.diagnostics
                native_finish_reason = exc.native_finish_reason
                usage = token_usage_from_output_limit(exc)
                cost = exc.approximate_cost
            elif isinstance(exc, FinishReasonError):
                partial_text = exc.partial_text
                native_finish_reason = exc.native_finish_reason
                # In-call totals: every repair send the attempt paid for.
                usage = token_usage_from_wire(exc.usage)
                cost = exc.approximate_cost
            elif isinstance(exc, StructuredOutputError):
                native_finish_reason = exc.native_finish_reason
                # The rejected answer and what it cost: a failed parse was
                # still paid for.
                partial_text = exc.raw_text
                if exc.usage is not None:
                    usage = token_usage_from_wire(exc.usage)
                cost = exc.approximate_cost
            elif (spent := _litellm.paid_completion_spend(exc)) is not None:
                # A repair re-ask that failed on transport: the rejected
                # answer before it was still paid for.
                usage = token_usage_from_wire(spent[0])
                cost = spent[1]
            raise
        except BaseException as exc:
            # A cancellation (a host's ``asyncio.timeout`` around the call, a
            # cancelled task) is a ``BaseException`` and bypasses the clause
            # above, so without this one the ``finally`` would record
            # ``error=None, response=None``: a success that returned nothing.
            # It is recorded as cancelled instead, and re-raised untouched.
            # The finalizer captures and submits without waiting while this
            # cancellation unwinds. Delivery can finish later or be dropped.
            error = error_text(exc)
            failure = exc
            raise
        finally:
            duration_ms = (time.monotonic() - start_t) * 1000
            resolved_model, resolved_provider = resolve_model_and_provider(args.model, provider)
            response_dump = _dump_for_log(response, feature, label)
            _ = await record_call_async(
                LLMCallRecord(
                    started_at=started_at,
                    feature=feature,
                    label=label,
                    model=resolved_model,
                    provider=resolved_provider,
                    temperature=sent_temperature,
                    duration_ms=duration_ms,
                    schema=output_schema.__name__,
                    prompt=snapshot_prompt(prompt),
                    requests=snapshot_data(requests),
                    response=response_dump,
                    error=error,
                    approximate_cost=cost,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    call_id=call_id,
                    attempt=attempt,
                    queue_wait_ms=current_queue_wait_ms(),
                    run_id=get_run_id(),
                    usage=usage_log_dict(usage),
                    output_limit=diagnostics.to_log_dict() if diagnostics is not None else None,
                    partial_text=diagnostics.partial_text
                    if diagnostics is not None
                    else partial_text,
                    native_finish_reason=native_finish_reason,
                    requested_service_tier=tiers.requested,
                    served_service_tier=tiers.served,
                    transport=record_transport(),
                    finish_reason=finish_reason,
                    retry=retry_disposition(failure, call_id=call_id),
                )
            )

    async def _run() -> T:
        return await run_with_policy(
            _attempt,
            policy=args.retry,
            tag=label or feature,
            validation_retry_on=result_validation_budget(args.retry),
            call_id=call_id,
        )

    async def _record_hit(
        response: T,
        source_call_id: str | None,
        started_at: datetime,
        start_t: float,
        rejection: BaseException | None,
        retry: RetryDisposition | None,
    ) -> None:
        nonlocal attempt_count
        # The hit is a pass of this logical call (an enclosing ``with_retries``
        # ledger has already counted the first); a rejected one is followed
        # by another pass, so each takes the next number.
        attempt_count += 1
        resolved_model, resolved_provider = resolve_model_and_provider(args.model, provider)
        _ = await record_call_async(
            LLMCallRecord(
                started_at=started_at,
                feature=feature,
                label=label,
                model=resolved_model,
                provider=resolved_provider,
                temperature=args.temperature,
                duration_ms=(time.monotonic() - start_t) * 1000,
                schema=output_schema.__name__,
                prompt=snapshot_prompt(prompt),
                response=_dump_for_log(response, feature, label),
                error=error_text(rejection) if rejection is not None else None,
                approximate_cost=0.0,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                call_id=call_id,
                attempt=attempt_offset + attempt_count,
                # Never queued: the queue-wait stamp would still hold the
                # previous attempt's value, so it is not read.
                queue_wait_ms=None,
                run_id=get_run_id(),
                usage=None,
                cache_hit=True,
                source_call_id=source_call_id,
                requested_service_tier=requested_tier(args),
                transport=record_transport(),
                retry=retry,
            )
        )

    return await run_cached(
        _run,
        prepared=prepared,
        prompt=prompt,
        output_schema=output_schema,
        # The answer text the provider sent, not a re-serialization: a hit
        # validates it once, strictly, exactly as the paid answer was.
        # ``None`` (no text: a host provider whose mode answers outside the
        # message content) stores nothing.
        encode=lambda _response: accepted_text or None,
        decode=lambda stored: output_schema.model_validate_json(stored, strict=True),
        on_result=on_result,
        record_hit=_record_hit,
    )


def _dump_for_log(
    response: BaseModel | None, feature: str, label: str | None
) -> dict[str, JsonValue] | None:
    """The log record's ``response``: the parsed result's ``model_dump``.

    ``None`` when there is no result; a :func:`fallback_log_dump` marker when
    the dump raises.
    """
    if response is None:
        return None
    try:
        # The cast only launders ``model_dump``'s ``dict[str, Any]``.
        return cast("dict[str, JsonValue]", response.model_dump())
    except Exception:
        # A custom @field_serializer/@model_serializer on the schema raised.
        # The dump exists only for the log, so it degrades to a marker naming
        # the type with a bounded repr — logging must never break the call
        # (success path) or mask the real provider error (error path), and an
        # answer that existed must not read as ``null``. Same warn pattern as
        # the sink failures in llmkit.logging; report() contains an ordinary
        # exception from a host handler on the warning itself (a blocking
        # handler is not contained).
        _ = report(
            logger,
            logging.WARNING,
            "Failed to serialize LLM response for log %s/%s; recording a fallback",
            feature,
            label,
            exc_info=True,
        )
        return {**fallback_log_dump(response)}


def structured_llm_call_sync[T: BaseModel](
    prompt: str | Sequence[ChatMessage],
    output_schema: type[T],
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
    schema_repairs: int | Unset = UNSET,
    on_result: Callable[[T], Awaitable[None] | None] | None = None,
    options: LLMCallOptions | None = None,
) -> T:
    """Synchronous wrapper around :func:`structured_llm_call`.

    For the handful of synchronous call sites that cannot ``await``. Same
    arguments, same logging, same output as the async version; the coroutine is
    driven to completion via :func:`run_sync`, which routes it onto llmkit's
    single persistent event loop (handling running-loop detection). All three
    rate-limit dimensions — concurrency, RPM, and TPM — are acquired inside the
    async path: because every sync call shares that one persistent loop, the
    per-(provider, loop) async concurrency semaphore is genuinely shared and
    bounds sync fan-out across threads, with no separate calling-thread
    semaphore. ``max_tokens`` caps the completion length when set (parity with
    :func:`text_llm_call`); unset leaves it uncapped. ``reasoning_effort`` is
    forwarded identically (unset defers to ``options``, then to the provider
    the call runs on). ``service_tier`` is forwarded identically (unset defers
    to ``options``, then to the provider's configured tier; an explicit
    ``None`` asks for no tier). ``retry`` is the transient-error budget, inherited from
    the async path (default-on; pass :data:`~llmkit.NO_RETRY` to opt out).
    ``cache`` is the same response-cache opt-out (``False`` bypasses lookup
    and store). ``schema_repairs`` is the same in-call repair allowance
    (unset defers to ``options``, then to one re-ask). ``on_result`` is the same semantic-validation re-roll hook the
    async call takes (raise :class:`~llmkit.ResultValidationError` to reject a
    result and re-roll on the validation budget). ``options`` is the same
    opt-in :class:`LLMCallOptions` bundle the async call takes, with the same
    **config < options < explicit keyword** precedence; every argument is
    forwarded untouched.

    ``timeout`` must be a finite nonnegative number (not bool), or ``None``;
    invalid values raise ``ValueError`` before call admission (at first
    iteration for streams). It is seconds for one provider round trip, enforced by llmkit as
    on the async form; unset or ``None`` sets no deadline. The sync bridge adds
    no whole-call ceiling: as on the async form, the per-request timeout and
    the retry budget bound the call, with the configured cache ``timeout`` on
    each store read and write.
    """
    return run_sync(
        structured_llm_call(
            prompt,
            output_schema,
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
            schema_repairs=schema_repairs,
            on_result=on_result,
            options=options,
        ),
        timeout=None,
    )
