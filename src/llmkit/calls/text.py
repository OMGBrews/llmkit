"""The buffered plain-text call family.

The thinnest of the four: option merge, one transport call, one record built by
:func:`~llmkit.calls._shared.build_text_record`, wrapped in the shared retry
pass. An attempt that failed before an answer arrived logs ``response: None``,
distinct from a successful empty completion's ``""``; an answer the caller's
``on_result`` hook rejected is kept in ``response`` beside its ``error``. The
streaming surface differs on purpose and logs its partial transcript instead.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime

from llmkit._snapshot import snapshot_prompt
from llmkit._types import ChatMessage, ReasoningEffort, ServiceTier
from llmkit.calls._shared import (
    build_text_record,
    error_text,
    failed_finish_reason,
    prepare_call,
    requested_tier,
    result_validation_budget,
    run_cached,
    run_on_result,
    run_with_policy,
    token_usage_from_output_limit,
    token_usage_from_wire,
)
from llmkit.capture import record_call_async
from llmkit.exceptions import FinishReasonError, OutputLimitDiagnostics, OutputLimitError
from llmkit.logging.record import RequestSnapshot
from llmkit.options import UNSET, LLMCallOptions, Unset
from llmkit.providers import LLMProviderInterface, Provider
from llmkit.rate_limiting import begin_queue_wait, current_queue_wait_ms
from llmkit.retry import RetryDisposition, RetryPolicy, retry_disposition
from llmkit.run_scope import get_run_id
from llmkit.sync import run_sync
from llmkit.tools import TokenUsage


async def text_llm_call(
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
    on_result: Callable[[str], Awaitable[None] | None] | None = None,
    options: LLMCallOptions | None = None,
) -> str:
    """Call the LLM for a plain-text (non-structured) response.

    The non-streaming, plain-text counterpart to
    :func:`structured_llm_call`: callers that just want text back (and
    parse it themselves, e.g. as JSON) use this.

    Args:
        prompt: Either a plain string or a list of :class:`~llmkit.Message`
            dicts (``[{"role": "system", "content": "..."}, ...]``); a
            message's ``content`` may be a plain string or a list of
            content-part dicts for multimodal input.
        feature: Caller feature name; embedded in the log filename/body.
            Required as a telemetry forcing function (see
            :func:`structured_llm_call`); not part of :class:`LLMCallOptions`.
        label: Optional finer-grained identifier for the log filename.
        temperature: Sampling temperature passed to the provider. When
            neither this keyword nor ``options`` supplies a value it resolves
            to :data:`~llmkit.DEFAULT_TEMPERATURE` (``None``): no
            ``temperature`` kwarg is forwarded and the provider's default
            sampling applies. An explicit ``None`` does the same. An
            explicit number is forwarded; where LiteLLM or the provider
            refuses it as unsupported for the model (GPT-5 models with
            reasoning active, Claude 5.5-era models), the request is
            re-issued once without it and the call record shows ``None``.
        model: Optional model override. Unset defers to ``options``, then
            to the default model of the provider the call runs on (see
            :func:`structured_llm_call`).
        timeout: A finite nonnegative number (not bool), or ``None``; invalid
            values raise ``ValueError`` before call admission. Seconds for
            one provider round trip, a deadline llmkit
            enforces: a round trip still waiting at it is cut off with a
            ``TimeoutError``, which the default retry policy retries with a
            fresh deadline. The value is forwarded to LiteLLM too. ``0.0`` is
            accepted and fires at the first wait. Unset or ``None`` sets no
            deadline and sends no timeout keyword, leaving LiteLLM's default
            in effect.
        max_tokens: Optional cap on the completion length, forwarded to
            the provider when set. A completion the provider cuts off at the
            cap (or at its own ceiling) raises :class:`~llmkit.OutputLimitError`
            rather than returning the partial text.
        reasoning_effort: Optional per-call override of the provider's
            reasoning/thinking effort; unset defers to ``options``, then to
            the ``reasoning_effort`` of the provider the call runs on (see
            :func:`structured_llm_call`).
        service_tier: Optional provider service tier (see
            :func:`structured_llm_call`); unset defers to ``options``, then to
            the ``service_tier`` of the provider the call runs on, and an
            explicit ``None`` asks for no tier. A tier the route cannot honour
            raises :class:`~llmkit.ServiceTierUnsupportedError` before the
            response cache is read and before any request.
        provider: Optional provider for this call (see
            :func:`structured_llm_call`); unset defers to ``options``, then
            to the provider registered with
            :func:`~llmkit.configure_llm_client`.
        retry: Transient-error retry budget (default-on; see
            :func:`structured_llm_call`). Pass :data:`~llmkit.NO_RETRY` to
            opt out. Each attempt is its own logged call.
        cache: Response-cache participation (see
            :func:`structured_llm_call`): unset defers to ``options``, then to
            ``True``; ``False`` bypasses lookup, coalescing and store.
        on_result: Optional semantic-validation re-roll hook (see
            :func:`structured_llm_call`). Called with the response *text*; raise
            :class:`~llmkit.ResultValidationError` from it to reject a
            structurally-fine-but-wrong answer (e.g. text that fails to parse as
            the JSON you asked for) and re-roll on the validation budget. A
            cached answer is passed through it too. An ``async def`` hook is
            awaited, and a return value other than ``None`` raises
            :class:`TypeError`.
        options: Optional :class:`LLMCallOptions` bundle (see
            :func:`structured_llm_call`); explicit keywords here override it,
            it overrides config, and ``None`` leaves the flat path unchanged.

    Returns:
        The model's textual response, or the stored text when the response
        cache answered an identical earlier request.

    Raises:
        OutputLimitError: The provider reported ``finish_reason="length"``.
            The cut-off text is in ``exc.diagnostics.partial_text``, never
            returned as the answer, never cached, and not retried by
            default. ``content_filter`` raises :class:`~llmkit.ContentFilterError`;
            demonstrated native failures raise :class:`~llmkit.ProviderFailureError`.
            Missing and unknown reasons return normally without inspecting text.
        Any exception from the LLM provider — transient ones
        (``LLM_RECOVERABLE_ERRORS``) are retried per *retry*, others
        propagate immediately. The log is still written on every attempt
        with the error recorded, and its ``retry`` key says whether the call
        tried again or stopped there (see
        :attr:`~llmkit.logging.LLMCallRecord.retry`).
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
    attempt_count = 0

    async def _attempt() -> str:
        # Function-local + module-bound; see :mod:`llmkit._litellm`.
        import llmkit._litellm as _litellm

        nonlocal attempt_count
        attempt_count += 1
        attempt = attempt_offset + attempt_count
        begin_queue_wait()
        started_at = datetime.now(UTC)
        start_t = time.monotonic()
        # None until the transport returns: an attempt that failed before an
        # answer arrived logs ``response: None`` (per the LLMCallRecord
        # contract), distinct from a successful empty completion's
        # ``response: ""``; an answer ``on_result`` rejected keeps its text.
        # The streaming path differs on purpose — it logs the partial transcript.
        text: str | None = None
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
                text,
                cost,
                counts,
                native_finish_reason,
                finish_reason,
            ) = await _litellm.acompletion_text(
                snapshot_prompt(prompt),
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
            )
            sent_temperature = _litellm.sent_temperature(args.temperature)
            usage = token_usage_from_wire(counts)
            if on_result is not None:
                # A raise (ResultValidationError) rejects this text and re-rolls
                # within the validation budget; the attempt is still logged below.
                await run_on_result(on_result, text)
            return text
        except Exception as exc:
            # A truncation raises after the completion returned, so the
            # funnel already stamped what it sent.
            sent_temperature = _litellm.sent_temperature(sent_temperature)
            error = error_text(exc)
            failure = exc
            finish_reason = failed_finish_reason(exc, finish_reason)
            if isinstance(exc, OutputLimitError):
                # ``response`` stays None: the cut-off text is not an answer,
                # and is logged as ``partial_text`` instead.
                diagnostics = exc.diagnostics
                usage = token_usage_from_output_limit(exc)
                native_finish_reason = exc.native_finish_reason
                cost = exc.approximate_cost
            elif isinstance(exc, FinishReasonError):
                partial_text = exc.partial_text
                native_finish_reason = exc.native_finish_reason
                usage = token_usage_from_wire(exc.usage)
                # The provider answered, so the attempt was paid for.
                cost = exc.approximate_cost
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
            _ = await record_call_async(
                build_text_record(
                    queue_wait_ms=current_queue_wait_ms(),
                    run_id=get_run_id(),
                    started_at=started_at,
                    feature=feature,
                    label=label,
                    prompt=prompt,
                    text=text,
                    start_t=start_t,
                    temperature=sent_temperature,
                    model=args.model,
                    provider=provider,
                    error=error,
                    approximate_cost=cost,
                    schema="text",
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    call_id=call_id,
                    attempt=attempt,
                    usage=usage,
                    output_limit=diagnostics,
                    partial_text=partial_text,
                    native_finish_reason=native_finish_reason,
                    finish_reason=finish_reason,
                    requested_service_tier=tiers.requested,
                    served_service_tier=tiers.served,
                    requests=requests,
                    retry=retry_disposition(failure, call_id=call_id),
                )
            )

    async def _run() -> str:
        return await run_with_policy(
            _attempt,
            policy=args.retry,
            tag=label or feature,
            validation_retry_on=result_validation_budget(args.retry),
            call_id=call_id,
        )

    async def _record_hit(
        text: str,
        source_call_id: str | None,
        started_at: datetime,
        start_t: float,
        rejection: BaseException | None,
        retry: RetryDisposition | None,
    ) -> None:
        nonlocal attempt_count
        # The hit is this logical call's pass, numbered like any other
        # (see structured.py).
        attempt_count += 1
        _ = await record_call_async(
            build_text_record(
                queue_wait_ms=None,
                run_id=get_run_id(),
                started_at=started_at,
                feature=feature,
                label=label,
                prompt=prompt,
                text=text,
                start_t=start_t,
                temperature=args.temperature,
                model=args.model,
                provider=provider,
                error=error_text(rejection) if rejection is not None else None,
                approximate_cost=0.0,
                schema="text",
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                call_id=call_id,
                attempt=attempt_offset + attempt_count,
                cache_hit=True,
                source_call_id=source_call_id,
                requested_service_tier=requested_tier(args),
                retry=retry,
            )
        )

    return await run_cached(
        _run,
        prepared=prepared,
        prompt=prompt,
        output_schema=None,
        encode=lambda text: text,
        decode=lambda text: text,
        on_result=on_result,
        record_hit=_record_hit,
    )


def text_llm_call_sync(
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
    on_result: Callable[[str], Awaitable[None] | None] | None = None,
    options: LLMCallOptions | None = None,
) -> str:
    """Synchronous wrapper around :func:`text_llm_call`.

    Same arguments, same logging, same plain-text result as the async version;
    the coroutine is driven to completion via :func:`run_sync`, matching the
    structured sync wrapper — every rate-limit dimension (including the
    per-provider concurrency cap) is enforced inside the async path on the shared
    persistent loop, with no separate calling-thread semaphore (see
    :func:`structured_llm_call_sync`). ``service_tier`` is forwarded
    identically (unset defers to ``options``, then to the provider's
    configured tier; an explicit ``None`` asks for no tier).

    ``timeout`` must be a finite nonnegative number (not bool), or ``None``;
    invalid values raise ``ValueError`` before call admission (at first
    iteration for streams). It is seconds for one provider round trip, enforced by llmkit as
    on the async form; unset or ``None`` sets no deadline. The sync bridge adds
    no whole-call ceiling: as on the async form, the per-request timeout and
    the retry budget bound the call, with the configured cache ``timeout`` on
    each store read and write.
    """
    return run_sync(
        text_llm_call(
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
            on_result=on_result,
            options=options,
        ),
        timeout=None,
    )
