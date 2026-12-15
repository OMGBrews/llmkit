"""The question, answer and result types of :func:`~llmkit.decision_llm_call`.

A decision call asks a decision model closed questions about one input and
gets back each answer's probabilities rather than generated text. The types
speak LiteLLM's vendor-neutral decisions vocabulary — a yes/no question is a
*predicate*, beside *choice* and *score* questions — and mirror LiteLLM's
answer types field for field, so a reader of LiteLLM's documentation reads
these the same way. They are llmkit's own frozen dataclasses rather than
re-exports, because ``import llmkit`` must not import LiteLLM.

A question's name is its key in the mapping passed to the call; an answer is
returned under the same key, so neither type repeats the name.

It also holds :class:`DecisionRefusedError`, beside the answers it carries:
:mod:`llmkit.exceptions` cannot import these types without an import cycle
through :mod:`llmkit.tools`.

This module imports nothing from LiteLLM.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, cast, override

from llmkit.exceptions import LlmkitError
from llmkit.tools import TokenUsage

__all__ = [
    "DEFAULT_DECISION_MODEL",
    "MAX_DECISION_QUESTIONS",
    "ChoiceAnswer",
    "ChoiceOption",
    "ChoiceProbability",
    "ChoiceQuestion",
    "DecisionAnswer",
    "DecisionRefusedError",
    "DecisionQuestion",
    "DecisionResult",
    "PredicateAnswer",
    "PredicateQuestion",
    "ScoreAnswer",
    "ScoreLevel",
    "ScoreProbability",
    "ScoreQuestion",
]

#: The model a decision call uses when neither the call nor its options name
#: one. Never the provider's configured model, which is a chat model.
DEFAULT_DECISION_MODEL: Final = "gemini-decision-1"

#: The most questions one call may ask, LiteLLM's own limit.
MAX_DECISION_QUESTIONS: Final = 128

# LiteLLM's bounds on a choice question's options and a score question's
# levels, checked here so a question that cannot be sent fails when it is
# built rather than inside a call.
_MIN_CHOICES: Final = 2
_MAX_CHOICES: Final = 255
_MIN_LEVELS: Final = 2
_MAX_LEVELS: Final = 10


def _instructions(value: object, kind: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"a {kind} question needs non-empty instructions text, got {value!r}")
    return value


def _description(value: object, what: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{what} description must be a string or None, got {value!r}")
    return value


@dataclass(frozen=True)
class ChoiceOption:
    """One option of a :class:`ChoiceQuestion`.

    Attributes:
        value: What the answer's ``choice`` is when the model picks this
            option: a string, or a bool for a true/false choice.
        description: Optional text telling the model what the option means.
    """

    value: str | bool
    description: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.value, (str, bool)):  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
            raise ValueError(f"a choice option's value must be a str or a bool, got {self.value!r}")
        _ = _description(self.description, "a choice option's")


@dataclass(frozen=True)
class ScoreLevel:
    """One level of a :class:`ScoreQuestion`, lowest first.

    Attributes:
        label: The level's name, such as ``"low"``.
        description: Optional text telling the model what the level means.
    """

    label: str
    description: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label:  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
            raise ValueError(
                f"a score level's label must be a non-empty string, got {self.label!r}"
            )
        _ = _description(self.description, "a score level's")


@dataclass(frozen=True)
class PredicateQuestion:
    """A yes/no question. Its answer is the probability of yes.

    Attributes:
        instructions: The question to ask about the input.
    """

    instructions: str

    def __post_init__(self) -> None:
        _ = _instructions(self.instructions, "predicate")


def _choice_key(value: str | bool) -> str:
    """How the provider keys an option: a bool as ``"true"``/``"false"``, as LiteLLM does."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


@dataclass(frozen=True)
class ChoiceQuestion:
    """A question answered by picking one of two or more options.

    Attributes:
        instructions: The question to ask about the input.
        choices: The options, 2 to 255 of them, each a :class:`ChoiceOption`
            or a bare ``str``/``bool`` value. Stored as a tuple of
            :class:`ChoiceOption`. Values must be distinct, and a bool cannot
            share its text with a string option (``True`` and ``"true"``),
            because the provider keys both the same way.
    """

    instructions: str
    choices: Sequence[ChoiceOption | str | bool]

    def __post_init__(self) -> None:
        _ = _instructions(self.instructions, "choice")
        if isinstance(self.choices, (str, bytes)) or not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
            self.choices, Sequence
        ):
            raise ValueError(f"choices must be a sequence of options, got {self.choices!r}")
        options = tuple(
            option if isinstance(option, ChoiceOption) else ChoiceOption(option)
            for option in self.choices
        )
        if not _MIN_CHOICES <= len(options) <= _MAX_CHOICES:
            raise ValueError(
                f"a choice question needs {_MIN_CHOICES} to {_MAX_CHOICES} choices, "
                + f"got {len(options)}"
            )
        keys = {_choice_key(option.value) for option in options}
        if len(keys) != len(options):
            raise ValueError(
                "choice values must be distinct, and a bool cannot share its text with a "
                + f"string choice: {[option.value for option in options]!r}"
            )
        object.__setattr__(self, "choices", options)


@dataclass(frozen=True)
class ScoreQuestion:
    """A question answered on an ordered scale.

    Attributes:
        instructions: The question to ask about the input.
        levels: The scale, lowest first, 2 to 10 levels, each a
            :class:`ScoreLevel` or a bare ``str`` label. Stored as a tuple of
            :class:`ScoreLevel`.
    """

    instructions: str
    levels: Sequence[ScoreLevel | str]

    def __post_init__(self) -> None:
        _ = _instructions(self.instructions, "score")
        if isinstance(self.levels, (str, bytes)) or not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
            self.levels, Sequence
        ):
            raise ValueError(f"levels must be a sequence of levels, got {self.levels!r}")
        levels = tuple(
            level if isinstance(level, ScoreLevel) else ScoreLevel(level) for level in self.levels
        )
        if not _MIN_LEVELS <= len(levels) <= _MAX_LEVELS:
            raise ValueError(
                f"a score question needs {_MIN_LEVELS} to {_MAX_LEVELS} levels, got {len(levels)}"
            )
        object.__setattr__(self, "levels", levels)


DecisionQuestion = PredicateQuestion | ChoiceQuestion | ScoreQuestion
"""One closed question: a :class:`PredicateQuestion`, :class:`ChoiceQuestion` or :class:`ScoreQuestion`."""


@dataclass(frozen=True)
class PredicateAnswer:
    """The answer to a :class:`PredicateQuestion`.

    There is no confidence: the provider returns none for a yes/no question,
    and llmkit does not compute one.

    Attributes:
        probability: The probability that the answer is yes, from 0 to 1.
    """

    probability: float
    type: Literal["predicate"] = "predicate"


@dataclass(frozen=True)
class ChoiceProbability:
    """One option's probability in a :class:`ChoiceAnswer`."""

    value: str | bool
    probability: float


@dataclass(frozen=True)
class ChoiceAnswer:
    """The answer to a :class:`ChoiceQuestion`.

    Attributes:
        choice: The value of the option the model picked.
        probabilities: Every option's probability, in the question's order.
        confidence: The provider's confidence in the pick, or ``None`` when
            it returns none.
    """

    choice: str | bool
    probabilities: tuple[ChoiceProbability, ...]
    confidence: float | None = None
    type: Literal["choice"] = "choice"


@dataclass(frozen=True)
class ScoreProbability:
    """One level's probability in a :class:`ScoreAnswer`.

    ``value`` is the level's position on the scale, from 0 for the lowest.
    """

    value: int
    label: str
    probability: float


@dataclass(frozen=True)
class ScoreAnswer:
    """The answer to a :class:`ScoreQuestion`.

    Attributes:
        score: The score on the scale's positions, a float from 0 (the lowest
            level) to the highest position, as the provider returns it. It is
            not a level label.
        probabilities: Every level's probability, lowest first.
        confidence: The provider's confidence, or ``None`` when it returns
            none.
    """

    score: float
    probabilities: tuple[ScoreProbability, ...]
    confidence: float | None = None
    type: Literal["score"] = "score"


DecisionAnswer = PredicateAnswer | ChoiceAnswer | ScoreAnswer
"""One answer: a :class:`PredicateAnswer`, :class:`ChoiceAnswer` or :class:`ScoreAnswer`."""


@dataclass(frozen=True)
class DecisionResult:
    """What :func:`~llmkit.decision_llm_call` returns.

    A result never holds a refused question: any refusal raises
    :class:`~llmkit.DecisionRefusedError` instead.

    Attributes:
        answers: Each question's answer, keyed by the question's name, in the
            order the questions were given. Read-only.
        usage: The call's token usage. Decision models charge input tokens
            only, so ``completion_tokens`` is normally 0.
        approximate_cost: LiteLLM's cost estimate in USD, or ``None`` when it
            has none.
        model: The model that answered, as llmkit sent it (without the
            provider's routing prefix).
    """

    answers: Mapping[str, DecisionAnswer]
    usage: TokenUsage
    approximate_cost: float | None
    model: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "answers", MappingProxyType(dict(self.answers)))


def question_type(question: DecisionQuestion) -> Literal["predicate", "choice", "score"]:
    """The vocabulary word for *question*'s kind."""
    if isinstance(question, PredicateQuestion):
        return "predicate"
    if isinstance(question, ChoiceQuestion):
        return "choice"
    return "score"


def _options(question: ChoiceQuestion) -> tuple[ChoiceOption, ...]:
    return cast("tuple[ChoiceOption, ...]", tuple(question.choices))


def _levels(question: ScoreQuestion) -> tuple[ScoreLevel, ...]:
    return cast("tuple[ScoreLevel, ...]", tuple(question.levels))


def question_data(name: str, question: DecisionQuestion) -> dict[str, object]:
    """*question* as plain data in LiteLLM's request shape, with its *name*.

    The same mapping is what the transport sends and what the call record
    logs under ``questions``. Optional descriptions are left out when unset.
    """
    data: dict[str, object] = {
        "type": question_type(question),
        "name": name,
        "instructions": question.instructions,
    }
    if isinstance(question, ChoiceQuestion):
        data["choices"] = [
            {"value": option.value}
            | ({"description": option.description} if option.description is not None else {})
            for option in _options(question)
        ]
    elif isinstance(question, ScoreQuestion):
        data["levels"] = [
            {"label": level.label}
            | ({"description": level.description} if level.description is not None else {})
            for level in _levels(question)
        ]
    return data


def answer_data(answer: DecisionAnswer) -> dict[str, object]:
    """*answer* as plain data, the shape the call record logs under ``response``."""
    if isinstance(answer, PredicateAnswer):
        return {"type": answer.type, "probability": answer.probability}
    if isinstance(answer, ChoiceAnswer):
        return {
            "type": answer.type,
            "choice": answer.choice,
            "probabilities": [
                {"value": entry.value, "probability": entry.probability}
                for entry in answer.probabilities
            ],
            "confidence": answer.confidence,
        }
    return {
        "type": answer.type,
        "score": answer.score,
        "probabilities": [
            {"value": entry.value, "label": entry.label, "probability": entry.probability}
            for entry in answer.probabilities
        ],
        "confidence": answer.confidence,
    }


def answers_data(answers: Mapping[str, DecisionAnswer]) -> dict[str, dict[str, object]]:
    """Every answer as plain data, keyed by question name."""
    return {name: answer_data(answer) for name, answer in answers.items()}


def answer_matches(question: DecisionQuestion, answer: DecisionAnswer) -> bool:
    """Whether *answer* is the kind of answer *question* asks for."""
    return question_type(question) == answer.type


class DecisionRefusedError(LlmkitError):
    """A decision call came back with one or more questions unanswered.

    LiteLLM reports a refusal for a question whose answer is missing from the
    provider's response or is of the wrong kind. Any refusal fails the whole
    call; the answers to the other questions are kept here, and in the
    attempt's call record, because the call was paid for.

    Not retried by default: it is outside :data:`LLM_RECOVERABLE_ERRORS` and
    the default validation set. A caller who wants another attempt can list
    it in :attr:`~llmkit.RetryPolicy.retry_on`.

    Attributes:
        refused: The names of the refused questions, in question order.
        answers: The answers to every other question, keyed by name. Read-only.
        usage: The attempt's token usage, or ``None`` when none was reported.
        approximate_cost: LiteLLM's cost estimate in USD, or ``None``.
    """

    def __init__(
        self,
        refused: Sequence[str],
        answers: Mapping[str, DecisionAnswer],
        *,
        usage: TokenUsage | None = None,
        approximate_cost: float | None = None,
    ) -> None:
        self.refused: tuple[str, ...] = tuple(refused)
        self.answers: Mapping[str, DecisionAnswer] = MappingProxyType(dict(answers))
        self.usage: TokenUsage | None = usage
        self.approximate_cost: float | None = approximate_cost
        names = ", ".join(repr(name) for name in self.refused)
        super().__init__(f"the provider refused {len(self.refused)} decision question(s): {names}")

    @override
    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        # Keyword-only fields: rebuild through a partial so the error pickles,
        # as the other errors carrying a paid attempt's state do.
        return (
            functools.partial(type(self), usage=self.usage, approximate_cost=self.approximate_cost),
            (self.refused, dict(self.answers)),
        )
