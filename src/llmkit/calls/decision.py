"""The decision call family: closed questions answered with probabilities.

llmkit's one call that is not a chat completion. A decision model reads one
input and answers named closed questions — yes/no (*predicate*), *choice* and
*score*, LiteLLM's vendor-neutral vocabulary — with each answer's
probabilities instead of generated text. The transport is LiteLLM's decisions
surface (``litellm.adecisions``), reached through
:func:`llmkit._litellm.adecide`.

What it shares with the chat families: option merging for the settings it
has, the retry pass (:func:`~llmkit.calls._shared.run_with_policy`), the
route's rate-limit slot, adaptive limit and circuit breaker, the public fake
transport, and one :class:`~llmkit.LLMCallRecord` per attempt with
``schema: "decision"``. What it does not have: the response cache, sampling,
output-length, reasoning and service-tier settings, and ``on_result``.

The first version serves Google AI Studio only (see :data:`_DECISION_ROUTES`):
every other route is refused before the call is claimed, rate limited, logged
or sent.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Final

from llmkit._snapshot import snapshot_data
from llmkit._transport import WireRefusal
from llmkit.calls._shared import error_text, record_transport, run_with_policy, usage_log_dict
from llmkit.capture import record_call_async
from llmkit.decisions import (
    DEFAULT_DECISION_MODEL,
    MAX_DECISION_QUESTIONS,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionQuestion,
    DecisionRefusedError,
    DecisionResult,
    PredicateQuestion,
    ScoreQuestion,
    answer_matches,
    answers_data,
    question_data,
)
from llmkit.exceptions import DecisionRouteUnsupportedError
from llmkit.logging import LLMCallRecord
from llmkit.options import UNSET, LLMCallOptions, ResolvedCallArgs, Unset, resolve_call_args
from llmkit.providers import (
    GoogleProvider,
    LLMProviderInterface,
    Provider,
    build_provider,
    coerce_call_provider,
)
from llmkit.providers.base import active_config, client_configured
from llmkit.rate_limiting import begin_queue_wait, current_queue_wait_ms
from llmkit.retry import RetryPolicy, claim_logical_call, retry_disposition
from llmkit.run_scope import get_run_id
from llmkit.sync import run_sync
from llmkit.tools import TokenUsage

#: The provider classes a decision call may run on — the one place the
#: accepted set lives. Matched on the exact class, never on ``name`` (which
#: changes with a custom ``base_url``) and never on a subclass, so a
#: host-written provider is refused however it is built.
_DECISION_ROUTES: Final[tuple[type[LLMProviderInterface], ...]] = (GoogleProvider,)

#: The :class:`~llmkit.LLMCallOptions` fields a decision call has no use for.
#: A bundle that sets one is refused rather than silently ignored.
_CHAT_ONLY_OPTIONS: Final = (
    "temperature",
    "max_tokens",
    "reasoning_effort",
    "service_tier",
    "cache",
    "schema_repairs",
)


def _refuse_chat_options(options: LLMCallOptions | None) -> None:
    """Raise ``ValueError`` naming the first chat-only field *options* sets."""
    if options is None:
        return
    for name in _CHAT_ONLY_OPTIONS:
        if getattr(options, name) is not UNSET:
            raise ValueError(
                f"LLMCallOptions.{name} does not apply to a decision call; a decision "
                + "call honours only model, provider, retry and timeout from options"
            )


def _check_questions(
    input: str,
    questions: Mapping[str, DecisionQuestion],
) -> dict[str, DecisionQuestion]:
    """The questions as an owned dict in the caller's order, or ``ValueError``."""
    if not isinstance(input, str):  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
        raise ValueError(f"input must be a string, got {type(input).__name__}")  # pyright: ignore[reportUnreachable]  # reachable from untyped callers
    if not isinstance(questions, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
        raise ValueError(  # pyright: ignore[reportUnreachable]  # reachable from untyped callers
            "questions must be a mapping from question name to question, "
            + f"got {type(questions).__name__}"
        )
    owned = dict(questions)
    if not 1 <= len(owned) <= MAX_DECISION_QUESTIONS:
        raise ValueError(
            f"a decision call asks 1 to {MAX_DECISION_QUESTIONS} questions, got {len(owned)}"
        )
    for name, question in owned.items():
        if not isinstance(name, str) or not name:  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
            raise ValueError(f"a question name must be a non-empty string, got {name!r}")
        if not isinstance(question, (PredicateQuestion, ChoiceQuestion, ScoreQuestion)):  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
            raise ValueError(
                f"question {name!r} must be a PredicateQuestion, ChoiceQuestion or "
                + f"ScoreQuestion, got {type(question).__name__}"
            )
    return owned


def _resolve_provider(args: ResolvedCallArgs) -> LLMProviderInterface:
    """The provider the call runs on, refused unless it serves decisions.

    Built strictly: unlike the chat families, a build failure raises here,
    before the call is claimed, because the route must be known to refuse it.
    """
    provider = coerce_call_provider(args.provider)
    if provider is None:
        if not client_configured():
            _ = active_config()  # raises LLMClientNotConfiguredError, naming the fix
        provider = build_provider()
    if type(provider) not in _DECISION_ROUTES:
        raise DecisionRouteUnsupportedError(
            "decision calls are served on Google AI Studio only; this call's provider "
            + f"is {provider.name} ({type(provider).__name__})"
        )
    return provider


async def decision_llm_call(
    input: str,
    questions: Mapping[str, DecisionQuestion],
    *,
    feature: str,
    label: str | None = None,
    model: str | None | Unset = UNSET,
    timeout: float | None | Unset = UNSET,
    provider: LLMProviderInterface | Provider | None | Unset = UNSET,
    retry: RetryPolicy | Unset = UNSET,
    options: LLMCallOptions | None = None,
) -> DecisionResult:
    """Ask a decision model closed questions about *input*.

    A decision model does not write text: it returns, for each question, the
    probabilities of its possible answers. Questions use LiteLLM's
    vendor-neutral vocabulary: :class:`~llmkit.PredicateQuestion` (yes/no),
    :class:`~llmkit.ChoiceQuestion` and :class:`~llmkit.ScoreQuestion`.

    Served on Google AI Studio only, by Gemini Decision 1 unless the call
    names another model. The call shares the route's rate-limit budget,
    adaptive limit and circuit breaker with its chat calls (one budget per
    endpoint), so a burst of slow chat calls on the same route delays
    decision calls too.

    Args:
        input: The text the questions are about.
        questions: The questions, keyed by name; 1 to 128 of them. Answers
            come back under the same names.
        feature: Caller feature name; embedded in the log filename and body,
            as on every call.
        label: Optional finer-grained identifier for the log filename.
        model: The decision model. Unset defers to ``options``, then to
            :data:`~llmkit.decisions.DEFAULT_DECISION_MODEL`
            (``"gemini-decision-1"``) — never to the provider's configured
            model, which is a chat model.
        timeout: Seconds for one provider round trip, enforced by llmkit and
            forwarded to LiteLLM, as on the chat calls; ``None`` sets no
            deadline. Invalid values raise ``ValueError`` before any request.
        provider: The provider for this call; unset defers to ``options``,
            then to the registered provider. It must be llmkit's
            :class:`~llmkit.providers.GoogleProvider` (a custom ``base_url``
            is fine); any other raises
            :class:`~llmkit.DecisionRouteUnsupportedError` before any request.
        retry: Transient-error retry budget, default-on; each attempt is its
            own logged call. Pass :data:`~llmkit.NO_RETRY` to opt out. The
            policy's validation budget does not apply: a decision call has no
            answer to repair.
        options: Optional :class:`~llmkit.LLMCallOptions`. Only ``model``,
            ``provider``, ``retry`` and ``timeout`` apply; a bundle that sets
            any other field raises ``ValueError``.

    Returns:
        A :class:`~llmkit.DecisionResult`: the answers keyed by question name,
        token usage and LiteLLM's cost estimate.

    Raises:
        DecisionRefusedError: The provider left one or more questions
            unanswered. It names them and carries the other answers, usage
            and cost; it is not retried by default.
        DecisionRouteUnsupportedError: The provider is not Google AI Studio.
        ValueError: An invalid input, question mapping, setting, or a
            chat-only field set on ``options``.
        Any exception from the provider — transient ones are retried per
        *retry*, others propagate immediately. Every attempt is logged,
        and a failed attempt's ``retry`` key says whether the call tried
        again or stopped there (see
        :attr:`~llmkit.logging.LLMCallRecord.retry`).
    """
    _refuse_chat_options(options)
    args = resolve_call_args(
        options,
        temperature=UNSET,
        model=model,
        max_tokens=UNSET,
        reasoning_effort=UNSET,
        retry=retry,
        provider=provider,
        cache=UNSET,
        timeout=timeout,
    )
    owned = _check_questions(input, questions)
    call_provider = _resolve_provider(args)
    decision_model = args.model or DEFAULT_DECISION_MODEL
    question_log = [question_data(name, question) for name, question in owned.items()]
    call_id, attempt_offset = claim_logical_call(feature, label)
    attempt_count = 0

    async def _attempt() -> DecisionResult:
        # Function-local + module-bound; see :mod:`llmkit._litellm`.
        import llmkit._litellm as _litellm

        nonlocal attempt_count
        attempt_count += 1
        attempt = attempt_offset + attempt_count
        begin_queue_wait()
        started_at = datetime.now(UTC)
        start_t = time.monotonic()
        # None until the transport returns, as on the chat families; a refused
        # call logs the answers it did get.
        answered: dict[str, DecisionAnswer] | None = None
        usage: TokenUsage | None = None
        cost: float | None = None
        error: str | None = None
        # The exception this attempt raised, for the record's ``retry``.
        failure: BaseException | None = None
        try:
            response = await _litellm.adecide(
                input,
                owned,
                model=decision_model,
                provider=call_provider,
                timeout=args.timeout,
                feature=feature,
                label=label,
                call_id=call_id,
                attempt=attempt,
            )
            wire = response.usage
            usage = TokenUsage(wire.prompt_tokens, wire.completion_tokens, wire.total_tokens)
            cost = response.cost
            # Built from the questions asked, in their order, so a double's
            # answer to a question nobody asked, or of the wrong kind, can
            # never reach the result: the latter is a refusal.
            answered = {}
            refused_names: list[str] = []
            for name, question in owned.items():
                answer = response.answers.get(name, WireRefusal())
                if isinstance(answer, WireRefusal) or not answer_matches(question, answer):
                    refused_names.append(name)
                else:
                    answered[name] = answer
            refused = tuple(refused_names)
            if refused:
                raise DecisionRefusedError(refused, answered, usage=usage, approximate_cost=cost)
            return DecisionResult(
                answers=answered, usage=usage, approximate_cost=cost, model=decision_model
            )
        except BaseException as exc:
            # Exceptions and cancellations alike: without this a cancelled
            # attempt would record ``error=None``, a success with no answer.
            error = error_text(exc)
            failure = exc
            raise
        finally:
            _ = await record_call_async(
                LLMCallRecord(
                    started_at=started_at,
                    feature=feature,
                    label=label,
                    model=decision_model,
                    provider=call_provider.name,
                    temperature=None,
                    duration_ms=(time.monotonic() - start_t) * 1000,
                    schema="decision",
                    prompt=input,
                    response=answers_data(answered) if answered is not None else None,
                    error=error,
                    approximate_cost=cost,
                    call_id=call_id,
                    attempt=attempt,
                    queue_wait_ms=current_queue_wait_ms(),
                    run_id=get_run_id(),
                    usage=usage_log_dict(usage),
                    transport=record_transport(),
                    questions=snapshot_data(question_log, "questions"),
                    retry=retry_disposition(failure, call_id=call_id),
                )
            )

    return await run_with_policy(
        _attempt,
        policy=args.retry,
        tag=label or feature,
        # A decision call has no validation lane: nothing it raises is a
        # rejected answer that another attempt could repair. A pydantic
        # ValidationError here is LiteLLM refusing the request before sending
        # it, which a re-send cannot fix, so the default policy's validation
        # budget (LLM_SCHEMA_ERRORS) does not apply.
        validation_retry_on=(),
        call_id=call_id,
    )


def decision_llm_call_sync(
    input: str,
    questions: Mapping[str, DecisionQuestion],
    *,
    feature: str,
    label: str | None = None,
    model: str | None | Unset = UNSET,
    timeout: float | None | Unset = UNSET,
    provider: LLMProviderInterface | Provider | None | Unset = UNSET,
    retry: RetryPolicy | Unset = UNSET,
    options: LLMCallOptions | None = None,
) -> DecisionResult:
    """Synchronous wrapper around :func:`decision_llm_call`.

    Same arguments, logging, refusals and result as the async form; the
    coroutine runs to completion through :func:`~llmkit.run_sync` on the
    shared persistent loop, so every rate-limit dimension is enforced there
    as for the other sync wrappers. ``timeout`` bounds one round trip; the
    bridge adds no whole-call ceiling.
    """
    return run_sync(
        decision_llm_call(
            input,
            questions,
            feature=feature,
            label=label,
            model=model,
            timeout=timeout,
            provider=provider,
            retry=retry,
            options=options,
        ),
        timeout=None,
    )
