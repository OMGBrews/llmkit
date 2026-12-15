"""The decision call family through the public fake: answers, refusals, routes and records.

:func:`~llmkit.decision_llm_call` asks a decision model closed questions and
returns each answer's probabilities. Every behaviour here is observable through
the public call with the round trip answered by an :mod:`llmkit.testing` fake
installed with ``decide=``; nothing in ``llmkit`` is patched except the retry
jitter in the one test that runs the default retry policy. The adapter over
``litellm.adecisions`` is covered separately in
``tests/providers/test_decision_transport.py``.

The directory's autouse fixture registers a keyless Ollama config, which a
decision call refuses; tests that need Google AI Studio pass a
:class:`~llmkit.providers.GoogleProvider` built with a placeholder key, or
register one.
"""

from __future__ import annotations

import math
import pickle
import random
from collections.abc import AsyncIterator, Callable, Mapping, MutableMapping
from dataclasses import fields
from typing import cast

import httpx
import instructor
import openai
import pytest

from llmkit import (
    NO_RETRY,
    ChoiceAnswer,
    ChoiceOption,
    ChoiceProbability,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionQuestion,
    DecisionRefusedError,
    DecisionResult,
    DecisionRouteUnsupportedError,
    LLMCallOptions,
    LLMClientConfig,
    PredicateAnswer,
    PredicateQuestion,
    Provider,
    RetryPolicy,
    ScoreAnswer,
    ScoreLevel,
    ScoreProbability,
    ScoreQuestion,
    TokenUsage,
    capture_llm_records,
    configure_llm_client,
    decision_llm_call,
    decision_llm_call_sync,
    make_provider,
    text_llm_call,
)
from llmkit._transport import (
    CallContext,
    DecisionContext,
    WireChunk,
    WireDecision,
    WireRefusal,
    WireResponse,
    WireStreamEnd,
    push_double,
    remove_double,
)
from llmkit._types import ReasoningEffort, WireUsage
from llmkit.calls.decision import (
    _CHAT_ONLY_OPTIONS,  # the drift guard reads the refused set
)
from llmkit.decisions import MAX_DECISION_QUESTIONS
from llmkit.logging import LLMCallRecord
from llmkit.providers import GoogleProvider, LLMProviderInterface
from llmkit.retry import with_retries
from llmkit.testing import (
    REFUSED,
    DecisionReply,
    DecisionRequest,
    FakeTransport,
    Reply,
    install,
    rate_limit_error,
    server_error,
    service_unavailable_error,
)

_GOOGLE = GoogleProvider(api_key="placeholder")
_GOOGLE_NAME = "Google AI Studio"
_INPUT = "Win a free cruise! Reply now with your bank details."
_FAST_RETRY = RetryPolicy(max_attempts=3, backoff_base_seconds=0.0)


def _questions() -> dict[str, DecisionQuestion]:
    """One question of each kind, deliberately not in alphabetical order."""
    return {
        "spam": PredicateQuestion("Is this message spam?"),
        "tone": ChoiceQuestion(
            "What is the message's tone?",
            [ChoiceOption("calm", "Even and unhurried"), "urgent", True],
        ),
        "risk": ScoreQuestion(
            "How risky is replying?", ["low", ScoreLevel("mid", "Some risk"), "high"]
        ),
    }


_SPAM = PredicateAnswer(probability=0.97)
_TONE = ChoiceAnswer(
    choice="urgent",
    probabilities=(
        ChoiceProbability("calm", 0.05),
        ChoiceProbability("urgent", 0.9),
        ChoiceProbability(True, 0.05),
    ),
    confidence=0.8,
)
_RISK = ScoreAnswer(
    score=1.75,
    probabilities=(
        ScoreProbability(0, "low", 0.05),
        ScoreProbability(1, "mid", 0.15),
        ScoreProbability(2, "high", 0.8),
    ),
)
_ANSWERS: dict[str, DecisionAnswer] = {"spam": _SPAM, "tone": _TONE, "risk": _RISK}
_USAGE = TokenUsage(42, 0, 42)
_COST = 0.000_21


def _full_reply(_request: DecisionRequest) -> DecisionReply:
    return DecisionReply(dict(_ANSWERS), usage=_USAGE, cost=_COST)


def _expected_result(model: str = "gemini-decision-1") -> DecisionResult:
    return DecisionResult(answers=_ANSWERS, usage=_USAGE, approximate_cost=_COST, model=model)


def _use_google_config(model: str | None = "gemini-3.1-flash-lite") -> None:
    """Register Google AI Studio with a chat model; the autouse fixture restores it."""
    _ = configure_llm_client(
        lambda: LLMClientConfig(provider=Provider.GOOGLE, api_key="placeholder", model=model)
    )


# --- answers, sync/async agreement and the request the fake sees -------------------------------


async def test_answers_come_back_keyed_by_name_with_every_field() -> None:
    questions = _questions()
    with install(decide=_full_reply) as fake, capture_llm_records() as records:
        result = await decision_llm_call(
            _INPUT, questions, feature="triage", label="inbox", provider=_GOOGLE
        )

    assert result == _expected_result()
    assert list(result.answers) == ["spam", "tone", "risk"]
    tone = result.answers["tone"]
    assert isinstance(tone, ChoiceAnswer)
    assert tone.choice == "urgent"
    assert tone.confidence == 0.8
    assert [entry.value for entry in tone.probabilities] == ["calm", "urgent", True]
    risk = result.answers["risk"]
    assert isinstance(risk, ScoreAnswer)
    assert risk.confidence is None
    assert [(p.value, p.label) for p in risk.probabilities] == [(0, "low"), (1, "mid"), (2, "high")]
    assert result.usage == _USAGE
    assert result.approximate_cost == _COST
    assert result.model == "gemini-decision-1"

    [request] = fake.decision_requests
    assert request.kind == "decision"
    assert request.input == _INPUT
    assert list(request.questions) == ["spam", "tone", "risk"]
    assert dict(request.questions) == questions
    assert request.model == "gemini/gemini-decision-1"
    assert request.provider == _GOOGLE_NAME
    assert request.feature == "triage"
    assert request.label == "inbox"
    assert request.timeout is None
    assert request.attempt == 1
    [record] = records
    assert request.call_id is not None
    assert request.call_id == record.call_id
    # The chat fake is never consulted for a decision call.
    assert fake.requests == []


def test_sync_form_returns_what_the_async_form_does() -> None:
    with install(decide=_full_reply) as fake, capture_llm_records() as records:
        result = decision_llm_call_sync(_INPUT, _questions(), feature="triage", provider=_GOOGLE)

    # The same expected value the async test compares against.
    assert result == _expected_result()
    [request] = fake.decision_requests
    assert request.model == "gemini/gemini-decision-1"
    assert request.label is None
    assert request.attempt == 1
    [record] = records
    assert record.schema == "decision"
    assert record.call_id == request.call_id


async def test_an_async_decide_fake_is_awaited() -> None:
    async def decide(_request: DecisionRequest) -> DecisionReply:
        return DecisionReply({"spam": PredicateAnswer(0.25)})

    with install(decide=decide):
        result = await decision_llm_call(
            "hello",
            {"spam": PredicateQuestion("Spam?")},
            feature="f",
            provider=_GOOGLE,
        )
    assert dict(result.answers) == {"spam": PredicateAnswer(0.25)}
    # No usage reported: counts are None, not invented zeros.
    assert result.usage == TokenUsage(None, None, None)
    assert result.approximate_cost is None


async def test_the_fake_reply_must_be_a_decision_reply() -> None:
    def decide(_request: DecisionRequest) -> DecisionReply:
        return cast("DecisionReply", cast("object", Reply.text("not a decision")))

    with install(decide=decide), pytest.raises(TypeError, match="DecisionReply"):
        _ = await decision_llm_call(
            "x", {"a": PredicateQuestion("A?")}, feature="f", provider=_GOOGLE
        )


# --- the model -----------------------------------------------------------------------------------


async def test_default_model_is_gemini_decision_1_not_the_configured_chat_model() -> None:
    _use_google_config("gemini-3.1-flash-lite")
    with install(decide=_full_reply) as fake, capture_llm_records() as records:
        result = await decision_llm_call(_INPUT, _questions(), feature="f")
    assert result.model == "gemini-decision-1"
    [request] = fake.decision_requests
    assert request.model == "gemini/gemini-decision-1"
    assert request.provider == _GOOGLE_NAME
    [record] = records
    assert record.model == "gemini-decision-1"
    assert record.provider == _GOOGLE_NAME


async def test_a_provider_built_with_a_chat_model_still_defaults_to_the_decision_model() -> None:
    provider = GoogleProvider(api_key="placeholder", model="gemini-2.5-pro")
    with install(decide=_full_reply) as fake:
        _ = await decision_llm_call(_INPUT, _questions(), feature="f", provider=provider)
    assert [r.model for r in fake.decision_requests] == ["gemini/gemini-decision-1"]


@pytest.mark.parametrize(
    ("call_model", "options_model", "expected"),
    [
        ("gemini-decision-2", None, "gemini-decision-2"),
        (None, "gemini-decision-3", "gemini-decision-3"),
        ("gemini-decision-2", "gemini-decision-3", "gemini-decision-2"),
    ],
)
async def test_a_call_or_options_model_overrides_the_default(
    call_model: str | None, options_model: str | None, expected: str
) -> None:
    _use_google_config()
    options = LLMCallOptions(model=options_model) if options_model is not None else None
    with install(decide=_full_reply) as fake, capture_llm_records() as records:
        if call_model is not None:
            result = await decision_llm_call(
                _INPUT, _questions(), feature="f", model=call_model, options=options
            )
        else:
            result = await decision_llm_call(_INPUT, _questions(), feature="f", options=options)
    assert result.model == expected
    assert [r.model for r in fake.decision_requests] == [f"gemini/{expected}"]
    assert [r.model for r in records] == [expected]


async def test_the_google_member_builds_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "placeholder")
    with install(decide=_full_reply) as fake:
        _ = await decision_llm_call(_INPUT, _questions(), feature="f", provider=Provider.GOOGLE)
    assert [r.provider for r in fake.decision_requests] == [_GOOGLE_NAME]


# --- route refusal -------------------------------------------------------------------------------


def _built(member: Provider) -> LLMProviderInterface:
    """*member* built with placeholder credentials; no request leaves the process."""
    if member is Provider.OLLAMA:
        return make_provider(member)
    if member is Provider.BEDROCK:
        return make_provider(member, aws_region_name="us-east-1")
    if member is Provider.VERTEX:
        return make_provider(member, vertex_project="placeholder", vertex_location="us-east5")
    return make_provider(member, api_key="placeholder")


_REFUSED_MEMBERS = [member for member in Provider if member is not Provider.GOOGLE]


class _DelegatingGoogle:
    """A host-written provider that behaves exactly like Google AI Studio.

    It reports the same name, model and request keywords as the real class,
    so only the exact-class check can tell it apart.
    """

    def __init__(self) -> None:
        self._inner: GoogleProvider = GoogleProvider(api_key="placeholder")

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def instructor_mode(self) -> instructor.Mode:
        return self._inner.instructor_mode

    @property
    def strict_json_schema(self) -> bool:
        return self._inner.strict_json_schema

    @property
    def single_tool_call_per_schema(self) -> bool:
        return self._inner.single_tool_call_per_schema

    @property
    def compose_tools_schema(self) -> bool:
        return self._inner.compose_tools_schema

    def guard_compose_tools_schema(self, model: str | None) -> None:
        self._inner.guard_compose_tools_schema(model)

    @property
    def supports_tool_choice(self) -> bool:
        return self._inner.supports_tool_choice

    @property
    def reasoning_effort(self) -> ReasoningEffort | None:
        return self._inner.reasoning_effort

    def reasoning_kwargs(self, effort: ReasoningEffort, model: str) -> dict[str, object]:
        return self._inner.reasoning_kwargs(effort, model)

    def litellm_model(self, model: str | None = None) -> str:
        return self._inner.litellm_model(model)

    def completion_kwargs(self) -> dict[str, object]:
        return self._inner.completion_kwargs()


class _GoogleSubclass(GoogleProvider):
    """A host subclass of the accepted class: refused, since it may change the wire."""


async def _assert_refused_before_anything(
    *,
    provider: LLMProviderInterface | Provider | None = None,
    options: LLMCallOptions | None = None,
    match: str,
) -> None:
    with install(decide=_full_reply) as fake, capture_llm_records() as records:
        with pytest.raises(DecisionRouteUnsupportedError, match=match):
            if provider is None:
                _ = await decision_llm_call(_INPUT, _questions(), feature="f", options=options)
            else:
                _ = await decision_llm_call(
                    _INPUT, _questions(), feature="f", provider=provider, options=options
                )
    assert fake.decision_requests == []
    assert records == []


@pytest.mark.parametrize("member", _REFUSED_MEMBERS, ids=str)
async def test_every_other_built_in_route_is_refused_per_call(member: Provider) -> None:
    provider = _built(member)
    await _assert_refused_before_anything(provider=provider, match=type(provider).__name__)


@pytest.mark.parametrize("member", _REFUSED_MEMBERS, ids=str)
async def test_every_other_built_in_route_is_refused_through_options(member: Provider) -> None:
    provider = _built(member)
    await _assert_refused_before_anything(
        options=LLMCallOptions(provider=provider), match=type(provider).__name__
    )


async def test_a_member_and_the_registered_provider_are_refused_too() -> None:
    # Provider.OLLAMA builds with no credentials; the autouse fixture registers Ollama.
    await _assert_refused_before_anything(provider=Provider.OLLAMA, match="OllamaProvider")
    await _assert_refused_before_anything(match="OllamaProvider")


async def test_a_host_written_provider_is_refused_however_it_looks() -> None:
    host = _DelegatingGoogle()
    assert host.name == _GOOGLE_NAME
    await _assert_refused_before_anything(provider=host, match="_DelegatingGoogle")


async def test_a_google_provider_subclass_is_refused() -> None:
    await _assert_refused_before_anything(
        provider=_GoogleSubclass(api_key="placeholder"), match="_GoogleSubclass"
    )


async def test_a_google_provider_with_a_custom_base_url_is_accepted() -> None:
    provider = GoogleProvider(api_key="placeholder", base_url="https://gateway.example/v1beta")
    with install(decide=_full_reply) as fake, capture_llm_records() as records:
        result = await decision_llm_call(_INPUT, _questions(), feature="f", provider=provider)
    assert result == _expected_result()
    [request] = fake.decision_requests
    # The name changes with the endpoint; the route is still accepted.
    assert request.provider == provider.name
    assert request.provider != _GOOGLE_NAME
    assert [r.provider for r in records] == [provider.name]


async def test_the_route_is_checked_after_the_inputs() -> None:
    # A wrong route and a bad question mapping: the inputs are checked first,
    # and either way nothing reaches the fake.
    with install(decide=_full_reply) as fake, pytest.raises(ValueError, match="1 to 128"):
        _ = await decision_llm_call(_INPUT, {}, feature="f", provider=_built(Provider.OPENAI))
    assert fake.decision_requests == []


# --- options -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "options"),
    [
        ("temperature", LLMCallOptions(temperature=0.0)),
        ("max_tokens", LLMCallOptions(max_tokens=16)),
        ("reasoning_effort", LLMCallOptions(reasoning_effort="low")),
        ("service_tier", LLMCallOptions(service_tier="flex")),
        ("cache", LLMCallOptions(cache=False)),
        ("schema_repairs", LLMCallOptions(schema_repairs=0)),
        # Set beside fields a decision call honours, it is still refused.
        (
            "temperature",
            LLMCallOptions(model="gemini-decision-1", provider=_GOOGLE, temperature=1.0),
        ),
    ],
)
async def test_chat_only_options_are_refused_before_any_request(
    field: str, options: LLMCallOptions
) -> None:
    with install(decide=_full_reply) as fake, capture_llm_records() as records:
        with pytest.raises(ValueError, match=rf"LLMCallOptions\.{field} does not apply"):
            _ = await decision_llm_call(
                _INPUT, _questions(), feature="f", provider=_GOOGLE, options=options
            )
    assert fake.decision_requests == []
    assert records == []


async def test_options_model_provider_retry_and_timeout_are_honoured() -> None:
    options = LLMCallOptions(
        model="gemini-decision-9",
        provider=_GOOGLE,
        retry=NO_RETRY,
        timeout=7.5,
    )

    def decide(_request: DecisionRequest) -> DecisionReply:
        raise server_error()

    with install(decide=decide) as fake, pytest.raises(openai.InternalServerError):
        _ = await decision_llm_call(_INPUT, _questions(), feature="f", options=options)
    # NO_RETRY from options: one attempt, not the default three.
    [request] = fake.decision_requests
    assert request.model == "gemini/gemini-decision-9"
    assert request.provider == _GOOGLE_NAME
    assert request.timeout == 7.5


async def test_a_google_provider_with_tier_and_effort_configured_still_decides() -> None:
    provider = make_provider(
        Provider.GOOGLE, api_key="placeholder", service_tier="flex", reasoning_effort="high"
    )
    with install(decide=_full_reply) as fake:
        result = await decision_llm_call(_INPUT, _questions(), feature="f", provider=provider)
    assert result == _expected_result()
    assert len(fake.decision_requests) == 1


# --- refusals ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tone_entry",
    ["REFUSED", "missing", "wrong-kind"],
)
async def test_a_refused_question_fails_the_call_carrying_the_other_answers(
    tone_entry: str,
) -> None:
    answers: dict[str, DecisionAnswer | object] = {"spam": _SPAM, "risk": _RISK}
    if tone_entry == "REFUSED":
        answers["tone"] = REFUSED
    elif tone_entry == "wrong-kind":
        # A predicate answer to a choice question is not an answer to it.
        answers["tone"] = PredicateAnswer(0.5)

    def decide(_request: DecisionRequest) -> DecisionReply:
        return DecisionReply(cast("dict[str, DecisionAnswer]", answers), usage=_USAGE, cost=_COST)

    with install(decide=decide) as fake, capture_llm_records() as records:
        with pytest.raises(DecisionRefusedError) as caught:
            _ = await decision_llm_call(_INPUT, _questions(), feature="f", provider=_GOOGLE)

    # Were refusals silently dropped, the call would return a DecisionResult
    # without "tone" and pytest.raises would fail; were the error built from
    # every answer, "tone" would appear in .answers below.
    error = caught.value
    assert error.refused == ("tone",)
    assert dict(error.answers) == {"spam": _SPAM, "risk": _RISK}
    assert error.usage == _USAGE
    assert error.approximate_cost == _COST
    assert "'tone'" in str(error)
    # Not retried under the default policy: a retried refusal reaches the fake 3 times.
    assert len(fake.decision_requests) == 1

    [record] = records
    assert record.error is not None
    assert record.error.startswith("DecisionRefusedError")
    assert cast("object", record.response) == {
        "spam": {"type": "predicate", "probability": 0.97},
        "risk": {
            "type": "score",
            "score": 1.75,
            "probabilities": [
                {"value": 0, "label": "low", "probability": 0.05},
                {"value": 1, "label": "mid", "probability": 0.15},
                {"value": 2, "label": "high", "probability": 0.8},
            ],
            "confidence": None,
        },
    }
    assert record.questions is not None
    assert [q["name"] for q in record.questions] == ["spam", "tone", "risk"]
    assert record.usage is not None
    assert record.usage["prompt_tokens"] == 42
    assert record.approximate_cost == _COST


async def test_several_refusals_are_named_in_question_order() -> None:
    def decide(_request: DecisionRequest) -> DecisionReply:
        # Reply order is reversed; the error follows the question order.
        return DecisionReply({"risk": REFUSED, "tone": _TONE})

    with install(decide=decide), pytest.raises(DecisionRefusedError) as caught:
        _ = await decision_llm_call(_INPUT, _questions(), feature="f", provider=_GOOGLE)
    assert caught.value.refused == ("spam", "risk")
    assert dict(caught.value.answers) == {"tone": _TONE}
    assert caught.value.usage == TokenUsage(None, None, None)
    assert caught.value.approximate_cost is None


async def test_every_question_refused_logs_an_empty_response() -> None:
    with (
        install(decide=lambda _r: DecisionReply({})),
        capture_llm_records() as records,
        pytest.raises(DecisionRefusedError) as caught,
    ):
        _ = await decision_llm_call(_INPUT, _questions(), feature="f", provider=_GOOGLE)
    assert caught.value.refused == ("spam", "tone", "risk")
    assert dict(caught.value.answers) == {}
    assert [cast("object", r.response) for r in records] == [{}]


async def test_a_refusal_is_retried_only_when_the_policy_lists_it() -> None:
    def decide(request: DecisionRequest) -> DecisionReply:
        if request.attempt == 1:
            return DecisionReply({"spam": REFUSED})
        return DecisionReply({"spam": _SPAM})

    policy = RetryPolicy(max_attempts=2, backoff_base_seconds=0.0, retry_on=(DecisionRefusedError,))
    with install(decide=decide) as fake:
        result = await decision_llm_call(
            "x", {"spam": PredicateQuestion("Spam?")}, feature="f", provider=_GOOGLE, retry=policy
        )
    assert dict(result.answers) == {"spam": _SPAM}
    assert [r.attempt for r in fake.decision_requests] == [1, 2]


async def test_a_reply_naming_an_unknown_question_is_a_value_error() -> None:
    def decide(_request: DecisionRequest) -> DecisionReply:
        return DecisionReply({**_ANSWERS, "bogus": _SPAM})

    with install(decide=decide) as fake, pytest.raises(ValueError, match="'bogus'"):
        _ = await decision_llm_call(_INPUT, _questions(), feature="f", provider=_GOOGLE)
    assert len(fake.decision_requests) == 1


# --- transient errors and retry ------------------------------------------------------------------


@pytest.mark.parametrize(
    "make_error",
    [rate_limit_error, server_error, service_unavailable_error],
    ids=["rate_limit", "server", "service_unavailable"],
)
async def test_transient_errors_are_retried_one_record_per_attempt(
    make_error: Callable[[], Exception],
) -> None:
    def decide(request: DecisionRequest) -> DecisionReply:
        if request.attempt is not None and request.attempt < 3:
            raise make_error()
        return _full_reply(request)

    with install(decide=decide) as fake, capture_llm_records() as records:
        result = await decision_llm_call(
            _INPUT, _questions(), feature="f", label="retry", provider=_GOOGLE, retry=_FAST_RETRY
        )
    assert result == _expected_result()
    assert [r.attempt for r in fake.decision_requests] == [1, 2, 3]
    assert [r.attempt for r in records] == [1, 2, 3]
    assert len({r.call_id for r in records}) == 1
    assert records[0].call_id == fake.decision_requests[0].call_id
    assert [r.error is None for r in records] == [False, False, True]
    assert [cast("object", r.response) is None for r in records] == [True, True, False]
    assert all(r.schema == "decision" for r in records)


@pytest.mark.parametrize(
    "make_error",
    [rate_limit_error, server_error, service_unavailable_error],
    ids=["rate_limit", "server", "service_unavailable"],
)
async def test_no_retry_disables_transient_retry(make_error: Callable[[], Exception]) -> None:
    def decide(_request: DecisionRequest) -> DecisionReply:
        raise make_error()

    with (
        install(decide=decide) as fake,
        capture_llm_records() as records,
        pytest.raises(type(make_error())),
    ):
        _ = await decision_llm_call(
            _INPUT, _questions(), feature="f", provider=_GOOGLE, retry=NO_RETRY
        )
    assert len(fake.decision_requests) == 1
    assert len(records) == 1


async def test_a_permanent_error_is_not_retried() -> None:
    def decide(_request: DecisionRequest) -> DecisionReply:
        raise openai.AuthenticationError(
            "bad key",
            response=httpx.Response(401, request=httpx.Request("POST", "https://x.invalid")),
            body=None,
        )

    with (
        install(decide=decide) as fake,
        capture_llm_records() as records,
        pytest.raises(openai.AuthenticationError),
    ):
        _ = await decision_llm_call(
            _INPUT, _questions(), feature="f", provider=_GOOGLE, retry=_FAST_RETRY
        )
    assert len(fake.decision_requests) == 1
    assert [r.error is not None for r in records] == [True]


async def test_route_refusal_is_not_retried_and_claims_no_attempt() -> None:
    # Inside one outer with_retries loop, a call that claimed an attempt on
    # pass 1 would make the same (feature, label) call on pass 2 its attempt 2.
    # The refused route must claim nothing, so the Google call on pass 2 is
    # attempt 1. Outside a loop every call starts at 1, which could not tell.
    passes = 0

    async def _two_passes() -> DecisionResult:
        nonlocal passes
        passes += 1
        if passes == 1:
            with pytest.raises(DecisionRouteUnsupportedError):
                _ = await decision_llm_call(
                    _INPUT,
                    _questions(),
                    feature="claim",
                    provider=_built(Provider.OPENAI),
                    retry=NO_RETRY,
                )
            raise rate_limit_error(0)
        return await decision_llm_call(
            _INPUT, _questions(), feature="claim", provider=_GOOGLE, retry=NO_RETRY
        )

    with install(decide=_full_reply) as fake:
        _ = await with_retries(_two_passes, policy=_FAST_RETRY, label="claim")
    assert passes == 2
    assert [r.attempt for r in fake.decision_requests] == [1]


# --- timeout -------------------------------------------------------------------------------------


async def test_a_reply_slower_than_the_timeout_raises_timeout_error() -> None:
    with (
        install(decide=lambda _r: DecisionReply(dict(_ANSWERS), delay=5.0)) as fake,
        capture_llm_records() as records,
        pytest.raises(TimeoutError),
    ):
        _ = await decision_llm_call(
            _INPUT,
            _questions(),
            feature="f",
            provider=_GOOGLE,
            timeout=0.02,
            retry=RetryPolicy(max_attempts=2, backoff_base_seconds=0.0),
        )
    assert [r.attempt for r in fake.decision_requests] == [1, 2]
    assert [r.timeout for r in fake.decision_requests] == [0.02, 0.02]
    assert len(records) == 2
    assert all(r.error is not None and r.error.startswith("TimeoutError") for r in records)


async def test_a_timeout_is_retried_under_the_default_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Collapse the default policy's full-jitter backoff to no wait.
    monkeypatch.setattr(random, "uniform", lambda _a, _b: 0.0)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]  # a stand-in for random.uniform
    with (
        install(decide=lambda _r: DecisionReply(dict(_ANSWERS), delay=5.0)) as fake,
        pytest.raises(TimeoutError),
    ):
        _ = await decision_llm_call(
            _INPUT, _questions(), feature="f", provider=_GOOGLE, timeout=0.02
        )
    assert [r.attempt for r in fake.decision_requests] == [1, 2, 3]


async def test_a_reply_inside_the_timeout_succeeds() -> None:
    with install(decide=lambda _r: DecisionReply(dict(_ANSWERS), delay=0.01)):
        result = await decision_llm_call(
            _INPUT, _questions(), feature="f", provider=_GOOGLE, timeout=5.0
        )
    assert dict(result.answers) == _ANSWERS


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf, True, "5"], ids=repr)
async def test_an_invalid_timeout_raises_before_any_request(bad: object) -> None:
    with install(decide=_full_reply) as fake, capture_llm_records() as records:
        with pytest.raises(ValueError, match="timeout"):
            _ = await decision_llm_call(
                _INPUT,
                _questions(),
                feature="f",
                provider=_GOOGLE,
                timeout=cast("float", bad),
            )
        with pytest.raises(ValueError, match="timeout"):
            _ = await decision_llm_call(
                _INPUT,
                _questions(),
                feature="f",
                options=LLMCallOptions(provider=_GOOGLE, timeout=cast("float", bad)),
            )
    assert fake.decision_requests == []
    assert records == []


# --- the call record -----------------------------------------------------------------------------


async def test_the_record_holds_the_decision() -> None:
    with install(decide=_full_reply), capture_llm_records() as records:
        _ = await decision_llm_call(
            _INPUT, _questions(), feature="triage", label="inbox", provider=_GOOGLE
        )
    [record] = records
    assert isinstance(record, LLMCallRecord)
    assert record.schema == "decision"
    assert record.feature == "triage"
    assert record.label == "inbox"
    assert record.prompt == _INPUT
    assert record.error is None
    assert record.temperature is None
    assert record.model == "gemini-decision-1"
    assert record.provider == _GOOGLE_NAME
    assert record.transport == "fake"
    assert record.attempt == 1
    assert record.approximate_cost == _COST
    assert record.usage is not None
    assert (
        record.usage["prompt_tokens"],
        record.usage["completion_tokens"],
        record.usage["total_tokens"],
    ) == (42, 0, 42)
    assert cast("object", record.response) == {
        "spam": {"type": "predicate", "probability": 0.97},
        "tone": {
            "type": "choice",
            "choice": "urgent",
            "probabilities": [
                {"value": "calm", "probability": 0.05},
                {"value": "urgent", "probability": 0.9},
                {"value": True, "probability": 0.05},
            ],
            "confidence": 0.8,
        },
        "risk": {
            "type": "score",
            "score": 1.75,
            "probabilities": [
                {"value": 0, "label": "low", "probability": 0.05},
                {"value": 1, "label": "mid", "probability": 0.15},
                {"value": 2, "label": "high", "probability": 0.8},
            ],
            "confidence": None,
        },
    }
    assert record.questions == [
        {"type": "predicate", "name": "spam", "instructions": "Is this message spam?"},
        {
            "type": "choice",
            "name": "tone",
            "instructions": "What is the message's tone?",
            "choices": [
                {"value": "calm", "description": "Even and unhurried"},
                {"value": "urgent"},
                {"value": True},
            ],
        },
        {
            "type": "score",
            "name": "risk",
            "instructions": "How risky is replying?",
            "levels": [
                {"label": "low"},
                {"label": "mid", "description": "Some risk"},
                {"label": "high"},
            ],
        },
    ]


def _many(count: int) -> dict[str, DecisionQuestion]:
    return {f"q{index}": PredicateQuestion(f"Question {index}?") for index in range(count)}


@pytest.mark.parametrize(
    ("input_value", "questions", "match"),
    [
        ("x", {}, "1 to 128"),
        ("x", _many(MAX_DECISION_QUESTIONS + 1), "got 129"),
        ("x", {1: PredicateQuestion("A?")}, "non-empty string"),
        ("x", {"": PredicateQuestion("A?")}, "non-empty string"),
        ("x", {"a": "Is it?"}, "must be a PredicateQuestion"),
        ("x", {"a": PredicateAnswer(0.5)}, "got PredicateAnswer"),
        ("x", [PredicateQuestion("A?")], "must be a mapping"),
        (b"bytes", {"a": PredicateQuestion("A?")}, "input must be a string"),
        (None, {"a": PredicateQuestion("A?")}, "input must be a string"),
    ],
    ids=[
        "empty",
        "too-many",
        "int-name",
        "empty-name",
        "str-question",
        "answer-as-question",
        "list",
        "bytes-input",
        "none-input",
    ],
)
async def test_invalid_input_raises_before_any_request(
    input_value: object, questions: object, match: str
) -> None:
    with install(decide=_full_reply) as fake, capture_llm_records() as records:
        with pytest.raises(ValueError, match=match):
            _ = await decision_llm_call(
                cast("str", input_value),
                cast("Mapping[str, DecisionQuestion]", questions),
                feature="f",
                provider=_GOOGLE,
            )
    assert fake.decision_requests == []
    assert records == []


async def test_the_question_limit_itself_is_accepted() -> None:
    questions = _many(MAX_DECISION_QUESTIONS)

    def decide(request: DecisionRequest) -> DecisionReply:
        return DecisionReply({name: PredicateAnswer(0.5) for name in request.questions})

    with install(decide=decide):
        result = await decision_llm_call("x", questions, feature="f", provider=_GOOGLE)
    assert list(result.answers) == list(questions)


async def test_the_call_owns_its_questions_and_answers() -> None:
    questions = _questions()
    with install(decide=_full_reply) as fake:
        result = await decision_llm_call(_INPUT, questions, feature="f", provider=_GOOGLE)
    questions["extra"] = PredicateQuestion("Late?")
    assert list(fake.decision_requests[0].questions) == ["spam", "tone", "risk"]
    assert list(result.answers) == ["spam", "tone", "risk"]


@pytest.mark.parametrize(
    "build",
    [
        lambda: ChoiceQuestion("Pick", ["only"]),
        lambda: ChoiceQuestion("Pick", [str(index) for index in range(256)]),
        lambda: ChoiceQuestion("Pick", ["a", "a"]),
        lambda: ChoiceQuestion("Pick", [True, "true"]),
        lambda: ChoiceQuestion("Pick", ["false", False]),
        lambda: ChoiceQuestion("Pick", [ChoiceOption("a"), "a"]),
        lambda: ChoiceQuestion("Pick", "ab"),
        lambda: ChoiceQuestion("Pick", cast("list[str]", cast("object", [1, 2]))),
        lambda: ChoiceQuestion("", ["a", "b"]),
        lambda: ScoreQuestion("Rate", ["one"]),
        lambda: ScoreQuestion("Rate", [str(index) for index in range(11)]),
        lambda: ScoreQuestion("Rate", ["low", ""]),
        lambda: ScoreQuestion("   ", ["low", "high"]),
        lambda: PredicateQuestion(""),
        lambda: PredicateQuestion("\n\t "),
        lambda: ChoiceOption("a", description=cast("str", cast("object", 3))),
    ],
    ids=[
        "one-choice",
        "256-choices",
        "duplicate",
        "True-vs-true",
        "false-vs-False",
        "option-vs-str",
        "str-choices",
        "int-choices",
        "choice-empty-instructions",
        "one-level",
        "11-levels",
        "empty-level-label",
        "score-blank-instructions",
        "predicate-empty-instructions",
        "predicate-whitespace-instructions",
        "non-str-description",
    ],
)
def test_invalid_questions_fail_when_built(build: object) -> None:
    with pytest.raises(ValueError):
        _ = cast("type[object]", build)()


def test_valid_question_bounds_are_accepted() -> None:
    two = ChoiceQuestion("Pick", ["a", "b"])
    many = ChoiceQuestion("Pick", [str(index) for index in range(255)])
    # Distinct text: True keys as "true", which "True" does not collide with.
    mixed = ChoiceQuestion("Pick", [True, "True", False])
    assert len(two.choices) == 2
    assert len(many.choices) == 255
    assert all(isinstance(option, ChoiceOption) for option in mixed.choices)
    assert [cast("ChoiceOption", option).value for option in mixed.choices] == [
        True,
        "True",
        False,
    ]
    assert len(ScoreQuestion("Rate", ["lo", "hi"]).levels) == 2
    ten = ScoreQuestion("Rate", [str(index) for index in range(10)])
    assert all(isinstance(level, ScoreLevel) for level in ten.levels)
    assert isinstance(ten.levels, tuple)


# --- transport doubles without a decide hook -----------------------------------------------------


class _ChatOnlyDouble:
    """A transport double written before decision calls existed: no ``decide``."""

    async def respond(self, call: CallContext) -> WireResponse:
        _ = call
        return WireResponse(text="chat")

    async def stream(self, call: CallContext) -> AsyncIterator[WireChunk | WireStreamEnd]:
        _ = call
        yield WireStreamEnd()


async def test_a_double_without_decide_cannot_answer_a_decision_call() -> None:
    double = _ChatOnlyDouble()
    push_double(double)
    try:
        with pytest.raises(TypeError, match=r"_ChatOnlyDouble has no decide\(\) hook"):
            _ = await decision_llm_call(_INPUT, _questions(), feature="f", provider=_GOOGLE)
    finally:
        remove_double(double)


async def test_a_chat_only_fake_cannot_answer_a_decision_call() -> None:
    with (
        FakeTransport(lambda _request: Reply.text("chat")) as fake,
        pytest.raises(TypeError, match=r"no decide= function"),
    ):
        _ = await decision_llm_call(_INPUT, _questions(), feature="f", provider=_GOOGLE)
    assert fake.decision_requests == []


async def test_a_decide_only_fake_cannot_answer_a_chat_call() -> None:
    with (
        FakeTransport(decide=_full_reply) as fake,
        pytest.raises(TypeError, match=r"only a decide= function.*text call"),
    ):
        _ = await text_llm_call("hi", feature="f", retry=NO_RETRY)
    assert fake.requests == []
    assert fake.decision_requests == []


def test_a_fake_transport_needs_at_least_one_function() -> None:
    with pytest.raises(TypeError, match="needs a fake"):
        _ = FakeTransport()


# --- the result and error types ------------------------------------------------------------------


def test_the_refusal_error_pickles_with_its_fields() -> None:
    error = DecisionRefusedError(
        ["tone", "risk"], {"spam": _SPAM}, usage=_USAGE, approximate_cost=_COST
    )
    copy = cast("object", pickle.loads(pickle.dumps(error)))
    assert isinstance(copy, DecisionRefusedError)
    assert copy.refused == ("tone", "risk")
    assert dict(copy.answers) == {"spam": _SPAM}
    assert copy.usage == _USAGE
    assert copy.approximate_cost == _COST
    assert str(copy) == str(error)


def test_result_and_error_answers_are_read_only() -> None:
    source: dict[str, DecisionAnswer] = {"spam": _SPAM}
    result = DecisionResult(answers=source, usage=_USAGE, approximate_cost=None, model="m")
    error = DecisionRefusedError(["tone"], source)
    source["late"] = _SPAM  # the caller's dict was copied, not kept
    for answers in (result.answers, error.answers):
        assert dict(answers) == {"spam": _SPAM}
        with pytest.raises(TypeError):
            cast("MutableMapping[str, DecisionAnswer]", answers)["spam"] = _RISK


class _LeakyDouble(_ChatOnlyDouble):
    """A host double whose decide() answers an unasked question and one of the wrong kind."""

    async def decide(self, call: DecisionContext) -> WireDecision:
        _ = call
        return WireDecision(
            answers={
                "zzz": _SPAM,  # never asked
                "risk": _RISK,
                "tone": _SPAM,  # a predicate answer to a choice question
                "spam": _SPAM,
            },
            usage=WireUsage(prompt_tokens=5, completion_tokens=0, total_tokens=5),
        )


async def test_a_host_double_cannot_leak_unasked_or_wrong_kind_answers() -> None:
    # The public fake filters these itself; a host's own double does not, so
    # the call must: the unasked answer is dropped, the wrong kind is refused,
    # and what remains is in question order.
    double = _LeakyDouble()
    push_double(double)
    try:
        with capture_llm_records() as records, pytest.raises(DecisionRefusedError) as raised:
            _ = await decision_llm_call(_INPUT, _questions(), feature="f", provider=_GOOGLE)
    finally:
        remove_double(double)
    assert raised.value.refused == ("tone",)
    assert list(raised.value.answers) == ["spam", "risk"]
    [record] = records
    assert list(cast("dict[str, object]", record.response)) == ["spam", "risk"]


class _AnswerAllDouble(_ChatOnlyDouble):
    async def decide(self, call: DecisionContext) -> WireDecision:
        # Reversed order plus an extra name: the result follows the questions.
        answers: dict[str, DecisionAnswer | WireRefusal] = {"extra": _SPAM}
        for name in reversed(list(call.questions)):
            answers[name] = _ANSWERS[name]
        return WireDecision(answers=answers)


async def test_a_result_holds_exactly_the_asked_questions_in_order() -> None:
    double = _AnswerAllDouble()
    push_double(double)
    try:
        result = await decision_llm_call(_INPUT, _questions(), feature="f", provider=_GOOGLE)
    finally:
        remove_double(double)
    assert list(result.answers) == ["spam", "tone", "risk"]


def test_every_options_field_is_either_honoured_or_refused() -> None:
    # A field added to LLMCallOptions must be classified here, or a decision
    # call would ignore it silently.
    honoured = {"model", "provider", "retry", "timeout"}
    assert set(_CHAT_ONLY_OPTIONS) | honoured == {f.name for f in fields(LLMCallOptions)}
    assert not set(_CHAT_ONLY_OPTIONS) & honoured
