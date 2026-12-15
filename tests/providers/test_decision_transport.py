"""The decision adapter over ``litellm.adecisions``: request shape, answer reading, errors.

:func:`llmkit._litellm.adecide` is the only code that speaks LiteLLM's
decisions surface. These tests drive the public
:func:`~llmkit.decision_llm_call` with no fake installed and
``litellm.adecisions`` replaced by a coroutine that records its keyword
arguments and returns either plain objects or LiteLLM's own
``OpenAIDecisionResponse`` models, so what the adapter sends and how it reads
the answer are both pinned without a network.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Iterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import httpx
import litellm
import pytest
from litellm.types.decisions import (
    DecisionsBox,
    OpenAIBoxAnswer,
    OpenAIChoiceAnswer,
    OpenAIChoiceProbability,
    OpenAIDecisionAnswer,
    OpenAIDecisionResponse,
    OpenAIDecisionUsage,
    OpenAIPredicateAnswer,
    OpenAIRefusalAnswer,
    OpenAIScoreAnswer,
    OpenAIScoreProbability,
)
from pydantic import ValidationError

from llmkit import (
    NO_RETRY,
    ChoiceAnswer,
    ChoiceOption,
    ChoiceProbability,
    ChoiceQuestion,
    DecisionQuestion,
    DecisionRefusedError,
    PredicateAnswer,
    PredicateQuestion,
    RetryPolicy,
    ScoreAnswer,
    ScoreLevel,
    ScoreProbability,
    ScoreQuestion,
    TokenUsage,
    capture_llm_records,
    decision_llm_call,
)
from llmkit.exceptions import ServiceUnavailableError
from llmkit.providers import GoogleProvider
from llmkit.testing import DecisionReply, DecisionRequest, install


def _questions() -> dict[str, DecisionQuestion]:
    return {
        "spam": PredicateQuestion("Is this spam?"),
        "tone": ChoiceQuestion("Which tone?", [ChoiceOption("calm", "Unhurried"), "urgent"]),
        "risk": ScoreQuestion("How risky?", ["low", ScoreLevel("high", "Very")]),
    }


#: ``questions`` exactly as LiteLLM's vendor-neutral request expects them.
_WIRE_QUESTIONS: list[dict[str, object]] = [
    {"type": "predicate", "name": "spam", "instructions": "Is this spam?"},
    {
        "type": "choice",
        "name": "tone",
        "instructions": "Which tone?",
        "choices": [{"value": "calm", "description": "Unhurried"}, {"value": "urgent"}],
    },
    {
        "type": "score",
        "name": "risk",
        "instructions": "How risky?",
        "levels": [{"label": "low"}, {"label": "high", "description": "Very"}],
    },
]


def _litellm_response(
    *answers: OpenAIDecisionAnswer,
    input_tokens: int = 12,
    output_tokens: int = 0,
    total_tokens: int = 12,
    cost: float | None = 0.0042,
) -> OpenAIDecisionResponse:
    """A real LiteLLM decision response, with ``response_cost`` as LiteLLM stamps it."""
    response = OpenAIDecisionResponse(
        model="gemini-decision-1",
        answers=answers,
        usage=OpenAIDecisionUsage(
            input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens
        ),
    )
    if cost is not None:
        response._hidden_params = {"response_cost": cost}
    return response


def _full_answers() -> tuple[OpenAIDecisionAnswer, ...]:
    return (
        OpenAIPredicateAnswer(type="predicate", name="spam", probability=0.91),
        OpenAIChoiceAnswer(
            type="choice",
            name="tone",
            choice="urgent",
            probabilities=(
                OpenAIChoiceProbability(value="calm", probability=0.3),
                OpenAIChoiceProbability(value="urgent", probability=0.7),
            ),
            confidence=0.6,
        ),
        OpenAIScoreAnswer(
            type="score",
            name="risk",
            score=0.8,
            probabilities=(
                OpenAIScoreProbability(value=0, label="low", probability=0.2),
                OpenAIScoreProbability(value=1, label="high", probability=0.8),
            ),
            confidence=None,
        ),
    )


_EXPECTED = {
    "spam": PredicateAnswer(probability=0.91),
    "tone": ChoiceAnswer(
        choice="urgent",
        probabilities=(ChoiceProbability("calm", 0.3), ChoiceProbability("urgent", 0.7)),
        confidence=0.6,
    ),
    "risk": ScoreAnswer(
        score=0.8,
        probabilities=(ScoreProbability(0, "low", 0.2), ScoreProbability(1, "high", 0.8)),
        confidence=None,
    ),
}


class _Adecisions:
    """A stand-in for ``litellm.adecisions``: records kwargs, answers or raises in turn."""

    def __init__(self, *outcomes: object) -> None:
        self.calls: list[dict[str, object]] = []
        self._outcomes: list[object] = list(outcomes)

    async def __call__(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0) if len(self._outcomes) > 1 else self._outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def _no_ambient_gemini_endpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep a developer's ``GEMINI_API_BASE`` out of the request under test."""
    monkeypatch.delenv("GEMINI_API_BASE", raising=False)
    yield


def _patch(monkeypatch: pytest.MonkeyPatch, *outcomes: object) -> _Adecisions:
    fake = _Adecisions(*outcomes)
    monkeypatch.setattr(litellm, "adecisions", fake)
    return fake


_GOOGLE = GoogleProvider(api_key="placeholder")


# --- the request ---------------------------------------------------------------------------------


async def test_the_request_is_litellms_vendor_neutral_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _patch(monkeypatch, _litellm_response(*_full_answers()))
    with capture_llm_records() as records:
        result = await decision_llm_call(
            "Win a cruise!", _questions(), feature="f", provider=_GOOGLE
        )
    # Exactly these keys: no timeout when none is set, no api_base without a
    # base_url, and nothing from the chat path (temperature, reasoning, tier).
    assert fake.calls == [
        {
            "model": "gemini/gemini-decision-1",
            "input": "Win a cruise!",
            "questions": _WIRE_QUESTIONS,
            "api_key": "placeholder",
        }
    ]
    assert dict(result.answers) == _EXPECTED
    assert result.usage == TokenUsage(12, 0, 12)
    assert result.approximate_cost == 0.0042
    [record] = records
    assert record.transport == "provider"
    assert record.approximate_cost == 0.0042
    assert record.questions == _WIRE_QUESTIONS


async def test_base_url_timeout_and_model_reach_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _patch(monkeypatch, _litellm_response(*_full_answers()))
    provider = GoogleProvider(
        api_key="other-placeholder",
        base_url="https://gateway.example/v1beta",
        reasoning_effort="high",
        service_tier="flex",
    )
    _ = await decision_llm_call(
        "x", _questions(), feature="f", provider=provider, model="gemini-decision-2", timeout=9.0
    )
    assert fake.calls == [
        {
            "model": "gemini/gemini-decision-2",
            "input": "x",
            "questions": _WIRE_QUESTIONS,
            "timeout": 9.0,
            "api_key": "other-placeholder",
            "api_base": "https://gateway.example/v1beta",
        }
    ]


async def test_an_installed_fake_answers_instead_of_litellm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _patch(monkeypatch, AssertionError("litellm.adecisions must not be reached"))

    def decide(_request: DecisionRequest) -> DecisionReply:
        return DecisionReply(dict(_EXPECTED))

    with install(decide=decide):
        result = await decision_llm_call("x", _questions(), feature="f", provider=_GOOGLE)
    assert dict(result.answers) == _EXPECTED
    assert fake.calls == []


# --- reading the answers -------------------------------------------------------------------------


async def test_answers_are_matched_by_name_whatever_their_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = _patch(monkeypatch, _litellm_response(*reversed(_full_answers())))
    result = await decision_llm_call("x", _questions(), feature="f", provider=_GOOGLE)
    assert dict(result.answers) == _EXPECTED
    # Returned in question order, not the provider's.
    assert list(result.answers) == ["spam", "tone", "risk"]


async def test_unnamed_answers_are_matched_by_position(monkeypatch: pytest.MonkeyPatch) -> None:
    unnamed = tuple(answer.model_copy(update={"name": None}) for answer in _full_answers())
    _ = _patch(monkeypatch, _litellm_response(*unnamed))
    result = await decision_llm_call("x", _questions(), feature="f", provider=_GOOGLE)
    assert dict(result.answers) == _EXPECTED


async def test_plain_objects_are_read_by_attribute(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = SimpleNamespace(
        answers=[
            SimpleNamespace(type="predicate", name=None, probability=1),
        ],
        usage=SimpleNamespace(input_tokens=5, output_tokens=None, total_tokens=None),
    )
    _ = _patch(monkeypatch, raw)
    result = await decision_llm_call(
        "x", {"only": PredicateQuestion("Only?")}, feature="f", provider=_GOOGLE
    )
    # An int probability reads as a float; total falls back to the sum.
    assert dict(result.answers) == {"only": PredicateAnswer(probability=1.0)}
    assert result.usage == TokenUsage(5, None, 5)
    # No _hidden_params: no cost, not a crash.
    assert result.approximate_cost is None


def _ns(**fields: object) -> SimpleNamespace:
    return SimpleNamespace(**fields)


_CHOICE_ENTRIES = [_ns(value="calm", probability=0.4), _ns(value="urgent", probability=0.6)]
_SCORE_ENTRIES = [
    _ns(value=0, label="low", probability=0.5),
    _ns(value=1, label="high", probability=0.5),
]


@pytest.mark.parametrize(
    ("refused", "bad_answer"),
    [
        ("spam", None),
        ("spam", OpenAIRefusalAnswer(type="refusal", name="spam")),
        (
            "spam",
            OpenAIBoxAnswer(
                type="box",
                name="spam",
                box=DecisionsBox(top=0, bottom=1, left=0, right=1),
                confidence=0.9,
            ),
        ),
        ("spam", _ns(type="predicate", name="spam", probability="high")),
        ("spam", _ns(type="predicate", name="spam", probability=True)),
        ("spam", _ns(type="predicate", name="spam")),
        ("spam", _ns(type="mystery", name="spam", probability=0.5)),
        # The right shape for another question kind is still a refusal.
        ("spam", _ns(type="score", name="spam", score=1.0, probabilities=_SCORE_ENTRIES)),
        ("tone", _ns(type="choice", name="tone", choice=3, probabilities=_CHOICE_ENTRIES)),
        ("tone", _ns(type="choice", name="tone", choice="calm", probabilities="calm")),
        (
            "tone",
            _ns(
                type="choice",
                name="tone",
                choice="calm",
                probabilities=[_ns(value=1, probability=0.4)],
            ),
        ),
        (
            "tone",
            _ns(
                type="choice",
                name="tone",
                choice="calm",
                probabilities=[_ns(value="calm", probability=None)],
            ),
        ),
        ("risk", _ns(type="score", name="risk", score="1", probabilities=_SCORE_ENTRIES)),
        (
            "risk",
            _ns(
                type="score",
                name="risk",
                score=1.0,
                probabilities=[_ns(value=True, label="low", probability=0.5)],
            ),
        ),
        (
            "risk",
            _ns(
                type="score",
                name="risk",
                score=1.0,
                probabilities=[_ns(value=0, label=None, probability=0.5)],
            ),
        ),
        ("risk", _ns(type="predicate", name="risk", probability=0.5)),
    ],
    ids=[
        "missing",
        "refusal",
        "box",
        "str-probability",
        "bool-probability",
        "no-probability",
        "unknown-type",
        "score-for-predicate",
        "int-choice",
        "str-probabilities",
        "int-choice-value",
        "none-choice-probability",
        "str-score",
        "bool-level-value",
        "none-level-label",
        "predicate-for-score",
    ],
)
async def test_unreadable_answers_become_refusals(
    monkeypatch: pytest.MonkeyPatch, refused: str, bad_answer: object
) -> None:
    good = {
        "spam": _ns(type="predicate", name="spam", probability=0.5),
        "tone": _ns(type="choice", name="tone", choice="calm", probabilities=_CHOICE_ENTRIES),
        "risk": _ns(type="score", name="risk", score=0.5, probabilities=_SCORE_ENTRIES),
    }
    answers: list[object] = [answer for name, answer in good.items() if name != refused]
    if bad_answer is not None:
        answers.append(bad_answer)
    raw = _ns(answers=answers, usage=_ns(input_tokens=7, output_tokens=0, total_tokens=7))
    fake = _patch(monkeypatch, raw)
    raw._hidden_params = {"response_cost": 0.001}
    with capture_llm_records() as records, pytest.raises(DecisionRefusedError) as caught:
        _ = await decision_llm_call("x", _questions(), feature="f", provider=_GOOGLE)
    assert caught.value.refused == (refused,)
    assert set(caught.value.answers) == {"spam", "tone", "risk"} - {refused}
    assert caught.value.usage == TokenUsage(7, 0, 7)
    assert caught.value.approximate_cost == 0.001
    # Not retried by default.
    assert len(fake.calls) == 1
    [record] = records
    assert set(cast("dict[str, object]", record.response)) == {"spam", "tone", "risk"} - {refused}


async def test_a_real_litellm_refusal_answer_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    predicate, choice, _score = _full_answers()
    _ = _patch(
        monkeypatch,
        _litellm_response(predicate, choice, OpenAIRefusalAnswer(type="refusal", name="risk")),
    )
    with pytest.raises(DecisionRefusedError) as caught:
        _ = await decision_llm_call("x", _questions(), feature="f", provider=_GOOGLE)
    assert caught.value.refused == ("risk",)
    assert dict(caught.value.answers) == {"spam": _EXPECTED["spam"], "tone": _EXPECTED["tone"]}
    assert caught.value.usage == TokenUsage(12, 0, 12)
    assert caught.value.approximate_cost == 0.0042


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (_ns(input_tokens=30, output_tokens=0, total_tokens=30), TokenUsage(30, 0, 30)),
        (_ns(input_tokens=30, output_tokens=2, total_tokens=None), TokenUsage(30, 2, 32)),
        (_ns(input_tokens=30), TokenUsage(30, None, 30)),
        (
            _ns(input_tokens=True, output_tokens="1", total_tokens=None),
            TokenUsage(None, None, None),
        ),
        (None, TokenUsage(None, None, None)),
    ],
    ids=["full", "no-total", "input-only", "non-int", "absent"],
)
async def test_usage_is_mapped_from_input_and_output_tokens(
    monkeypatch: pytest.MonkeyPatch, usage: object, expected: TokenUsage
) -> None:
    raw = _ns(answers=[_ns(type="predicate", name="a", probability=0.5)], usage=usage)
    _ = _patch(monkeypatch, raw)
    result = await decision_llm_call(
        "x", {"a": PredicateQuestion("A?")}, feature="f", provider=_GOOGLE
    )
    assert result.usage == expected


# --- errors --------------------------------------------------------------------------------------


def _native_503() -> litellm.exceptions.ServiceUnavailableError:
    return litellm.exceptions.ServiceUnavailableError(
        message="decisions overloaded",
        llm_provider="gemini",
        model="gemini-decision-1",
        response=httpx.Response(
            503, request=httpx.Request("POST", "https://generativelanguage.example/decide")
        ),
    )


async def test_a_native_503_is_reraised_as_llmkits_service_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = _native_503()
    fake = _patch(monkeypatch, native)
    with capture_llm_records() as records, pytest.raises(ServiceUnavailableError) as caught:
        _ = await decision_llm_call(
            "x", _questions(), feature="f", provider=_GOOGLE, retry=NO_RETRY
        )
    assert type(caught.value) is ServiceUnavailableError
    assert caught.value.__cause__ is native
    assert len(fake.calls) == 1
    [record] = records
    assert record.error is not None
    assert "ServiceUnavailableError" in record.error


async def test_a_native_503_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _patch(monkeypatch, _native_503(), _litellm_response(*_full_answers()))
    with capture_llm_records() as records:
        result = await decision_llm_call(
            "x",
            _questions(),
            feature="f",
            provider=_GOOGLE,
            retry=RetryPolicy(max_attempts=2, backoff_base_seconds=0.0),
        )
    assert dict(result.answers) == _EXPECTED
    assert len(fake.calls) == 2
    assert [r.attempt for r in records] == [1, 2]
    assert len({r.call_id for r in records}) == 1


async def test_a_permanent_litellm_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    error = litellm.exceptions.BadRequestError(
        message="bad question", model="gemini-decision-1", llm_provider="gemini"
    )
    fake = _patch(monkeypatch, error)
    with pytest.raises(litellm.exceptions.BadRequestError):
        _ = await decision_llm_call("x", _questions(), feature="f", provider=_GOOGLE)
    assert len(fake.calls) == 1


# --- the rate limiter ----------------------------------------------------------------------------


@pytest.fixture
def debits() -> Iterator[list[tuple[str, int | None]]]:
    """Every ``(route name, token count)`` a decision debits on its rate-limit slot."""
    recorded: list[tuple[str, int | None]] = []

    @asynccontextmanager
    async def _acquire(name: str) -> AsyncGenerator[MagicMock]:
        slot = MagicMock()

        def record_tokens(tokens: int | None) -> None:
            recorded.append((name, tokens))

        slot.record_tokens = record_tokens
        yield slot

    with patch("llmkit._litellm.GlobalRateLimiter.acquire_async", _acquire):
        yield recorded


async def test_the_input_tokens_are_debited_on_the_routes_slot(
    monkeypatch: pytest.MonkeyPatch, debits: list[tuple[str, int | None]]
) -> None:
    _ = _patch(
        monkeypatch,
        _litellm_response(*_full_answers(), input_tokens=321, output_tokens=0, total_tokens=321),
    )
    _ = await decision_llm_call("x", _questions(), feature="f", provider=_GOOGLE)
    assert debits == [("Google AI Studio", 321)]


async def test_a_fakes_usage_is_debited_like_a_providers(
    debits: list[tuple[str, int | None]],
) -> None:
    def decide(_request: DecisionRequest) -> DecisionReply:
        return DecisionReply(dict(_EXPECTED), usage=TokenUsage(55, 0, 55))

    with install(decide=decide):
        _ = await decision_llm_call("x", _questions(), feature="f", provider=_GOOGLE)
    assert debits == [("Google AI Studio", 55)]


async def test_a_nameless_answer_never_displaces_a_named_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Position 0 is nameless, and "spam" is answered by name later on: the
    # named answer wins, and the nameless one may only fill an unclaimed slot.
    nameless = OpenAIPredicateAnswer(type="predicate", name=None, probability=0.1)
    named = OpenAIPredicateAnswer(type="predicate", name="spam", probability=0.9)
    _ = _patch(monkeypatch, _litellm_response(nameless, *_full_answers()[1:], named))
    result = await decision_llm_call("x", _questions(), feature="f", provider=_GOOGLE)
    assert result.answers["spam"] == PredicateAnswer(probability=0.9)


async def test_a_request_validation_error_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # LiteLLM validates the request before sending it; re-sending cannot fix
    # it, so the default policy's validation budget must not re-send it.
    try:
        _ = OpenAIPredicateAnswer.model_validate({"type": "predicate"})
    except ValidationError as exc:
        invalid = exc
    else:  # pragma: no cover - the payload above is always invalid
        raise AssertionError("expected a ValidationError")
    fake = _patch(monkeypatch, invalid)
    with capture_llm_records() as records, pytest.raises(ValidationError):
        _ = await decision_llm_call("x", _questions(), feature="f", provider=_GOOGLE)
    assert len(fake.calls) == 1
    assert len(records) == 1


@pytest.mark.parametrize(
    ("call_timeout", "sent"), [(None, 7.0), (2.5, 2.5)], ids=["provider", "call-wins"]
)
async def test_a_provider_timeout_is_merged_not_duplicated(
    monkeypatch: pytest.MonkeyPatch, call_timeout: float | None, sent: float
) -> None:
    provider = GoogleProvider(api_key="placeholder")
    monkeypatch.setattr(
        provider, "completion_kwargs", lambda: {"api_key": "placeholder", "timeout": 7.0}
    )
    fake = _patch(monkeypatch, _litellm_response(*_full_answers()))
    _ = await decision_llm_call(
        "x", _questions(), feature="f", provider=provider, timeout=call_timeout
    )
    assert fake.calls[0]["timeout"] == sent
