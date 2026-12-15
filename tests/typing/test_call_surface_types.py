"""Type-level coverage for the public call-surface types.

These fixes (``Message``, ``ReasoningEffort``) are typing-only — runtime is
unchanged — so the real assertions live in the ``_typecheck_*`` bodies below
and are verified by ``basedpyright`` (the ``uv run python scripts/typecheck.py`` gate), not by
executing them. Those helpers are never run: ``test_typecheck_helpers_exist``
only references them (so they count as accessed and are analysed), while the
type checker inspects their bodies. The collected ``test_*`` functions are the
runtime half — the two types are public and a ``Message`` is a plain dict.

The negative cases carry ``# pyright: ignore[reportArgumentType]``. Because
``reportUnnecessaryTypeIgnoreComment`` is a CI-failing warning in this repo's
``recommended`` tier, an ignore that stops being necessary — a future change
that wrongly *widens* the accepted type — fails the gate. That makes each
negative a self-enforcing assertion that the shape is still rejected.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Generator, Mapping
from typing import assert_type

from pydantic import BaseModel

import llmkit
import llmkit.testing
from llmkit import (
    UNSET,
    ChoiceAnswer,
    ChoiceOption,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionQuestion,
    DecisionResult,
    LLMCallOptions,
    Message,
    PredicateAnswer,
    PredicateQuestion,
    Provider,
    ReasoningEffort,
    ScoreAnswer,
    ScoreLevel,
    ScoreQuestion,
    TextDeltaEvent,
    ToolCallResult,
    ToolComposeResult,
    ToolDefinition,
    Unset,
    decision_llm_call,
    decision_llm_call_sync,
    structured_llm_call,
    structured_llm_call_sync,
    text_llm_call,
    text_llm_call_stream,
    text_llm_call_stream_sync,
    text_llm_call_sync,
    tool_llm_call,
    tool_llm_call_stream,
    tool_llm_call_stream_sync,
    tool_llm_call_sync,
)
from llmkit.providers import GoogleProvider
from llmkit.testing import DecisionReply, DecisionRequest, install


class _Out(BaseModel):
    value: int


async def _typecheck_prompt_accepts_valid_shapes() -> None:
    # A plain string is the simplest prompt; return types stay precise.
    _ = assert_type(await structured_llm_call("hi", _Out, feature="t"), _Out)
    _ = assert_type(structured_llm_call_sync("hi", _Out, feature="t"), _Out)
    _ = assert_type(await text_llm_call("hi", feature="t"), str)
    _ = assert_type(text_llm_call_sync("hi", feature="t"), str)
    tools = [ToolDefinition("lookup", "", {"type": "object"})]
    _ = assert_type(await tool_llm_call("hi", tools, feature="t"), ToolCallResult)
    _ = assert_type(tool_llm_call_sync("hi", tools, feature="t"), ToolCallResult)
    _ = assert_type(
        await tool_llm_call("hi", tools, feature="t", output_schema=_Out), ToolComposeResult[_Out]
    )
    _ = assert_type(
        tool_llm_call_sync("hi", tools, feature="t", output_schema=_Out), ToolComposeResult[_Out]
    )

    # An inline list of message dicts matches Message structurally.
    _ = await structured_llm_call(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        _Out,
        feature="t",
    )

    # A variable annotated with the imported Message symbol — proves Message is
    # public API, not just an inline-literal shape the checker happens to match.
    msgs: list[Message] = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    _ = await text_llm_call(msgs, feature="t")

    # Multimodal content: the list-of-parts arm the old str-only content forbade.
    multimodal: list[Message] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": {"url": "https://example/img.png"}},
            ],
        }
    ]
    _ = await text_llm_call(multimodal, feature="t")

    # Streaming takes the same prompt shapes and keeps its generator return type.
    _ = assert_type(text_llm_call_stream(msgs, feature="t"), AsyncGenerator[str])

    # The streaming tool lane's committed shape, as a type: text events during
    # the turn, the completed result as the last item. ``assert_type`` is exact,
    # so widening or narrowing the union fails the gate.
    _ = assert_type(
        tool_llm_call_stream(msgs, tools, feature="t"),
        AsyncGenerator[TextDeltaEvent | ToolCallResult],
    )

    # The sync stream forms yield exactly what their async forms yield.
    _ = assert_type(text_llm_call_stream_sync(msgs, feature="t"), Generator[str])
    _ = assert_type(
        tool_llm_call_stream_sync(msgs, tools, feature="t"),
        Generator[TextDeltaEvent | ToolCallResult],
    )


async def _typecheck_reasoning_effort_accepts_values() -> None:
    # Canonical members, an arbitrary provider-specific string (the open ``| str``
    # arm — e.g. OpenAI's "minimal"), and None all type-check. There is
    # deliberately NO negative case for reasoning_effort: ``ReasoningEffort``
    # widens to ``str`` under the checker, so every string is accepted by design
    # (see the ReasoningEffort docstring). A typo like "hihg" is NOT a type error.
    for effort in ("disable", "lowest", "low", "medium", "high", "minimal"):
        eff: ReasoningEffort = effort
        _ = await text_llm_call("hi", feature="t", reasoning_effort=eff)
    _ = await text_llm_call("hi", feature="t", reasoning_effort=None)


async def _typecheck_temperature_accepts_none() -> None:
    # ``temperature=None`` — "use the provider default; send no temperature
    # kwarg" — is accepted on every public call surface, direct and through
    # options. Numeric values (including 0.0) remain accepted.
    _ = await structured_llm_call("hi", _Out, feature="t", temperature=None)
    _ = structured_llm_call_sync("hi", _Out, feature="t", temperature=None)
    _ = await text_llm_call("hi", feature="t", temperature=None)
    _ = text_llm_call_sync("hi", feature="t", temperature=None)
    _ = text_llm_call_stream("hi", feature="t", temperature=None)
    _ = await structured_llm_call("hi", _Out, feature="t", temperature=0.0)
    _ = await text_llm_call("hi", feature="t", temperature=0.7)
    opts: LLMCallOptions = LLMCallOptions(temperature=None)
    _ = await structured_llm_call("hi", _Out, feature="t", options=opts)
    _ = LLMCallOptions(temperature=0.4)

    # The documented typed-wrapper idiom, now widened: a wrapper typed
    # ``float | None | Unset`` forwards the sentinel unconditionally and
    # lets llmkit resolve "not passed" vs "None" vs a number.
    def wrapper(prompt: str, temperature: float | None | Unset = UNSET) -> None:
        _ = text_llm_call(prompt, feature="t", temperature=temperature)

    _ = wrapper


async def _typecheck_timeout_accepted_on_every_lane() -> None:
    tools = [ToolDefinition("lookup", "", {"type": "object"})]
    for timeout in (None, 0.0, 1.5, UNSET):
        _ = await structured_llm_call("hi", _Out, feature="t", timeout=timeout)
        _ = structured_llm_call_sync("hi", _Out, feature="t", timeout=timeout)
        _ = await text_llm_call("hi", feature="t", timeout=timeout)
        _ = text_llm_call_sync("hi", feature="t", timeout=timeout)
        _ = text_llm_call_stream("hi", feature="t", timeout=timeout)
        _ = text_llm_call_stream_sync("hi", feature="t", timeout=timeout)
        _ = await tool_llm_call("hi", tools, feature="t", timeout=timeout)
        _ = tool_llm_call_sync("hi", tools, feature="t", timeout=timeout)
        _ = await tool_llm_call("hi", tools, feature="t", output_schema=_Out, timeout=timeout)
        _ = tool_llm_call_sync("hi", tools, feature="t", output_schema=_Out, timeout=timeout)
        _ = tool_llm_call_stream("hi", tools, feature="t", timeout=timeout)
        _ = tool_llm_call_stream_sync("hi", tools, feature="t", timeout=timeout)
        _ = LLMCallOptions(timeout=timeout)


async def _typecheck_cache_accepted_on_every_caching_lane() -> None:
    # ``cache`` reaches the response cache from every lane that reads it — the
    # streamed text family included — directly and through options.
    _ = await text_llm_call("hi", feature="t", cache=False)
    _ = text_llm_call_sync("hi", feature="t", cache=False)
    _ = await structured_llm_call("hi", _Out, feature="t", cache=False)
    _ = assert_type(text_llm_call_stream("hi", feature="t", cache=False), AsyncGenerator[str])
    _ = text_llm_call_stream("hi", feature="t", options=LLMCallOptions(cache=False))
    _ = assert_type(text_llm_call_stream_sync("hi", feature="t", cache=False), Generator[str])


def _typecheck_prompt_rejects_invalid_shapes() -> None:
    # The raw wire shape the fix retired: dict[str, str] permits typo keys and
    # forbids multimodal content, so it is no longer assignable to the prompt.
    wire: list[dict[str, str]] = [{"role": "user", "content": "hi"}]
    _ = structured_llm_call_sync(wire, _Out, feature="t")  # pyright: ignore[reportArgumentType]

    # A bare list of strings was never a valid message list.
    strings: list[str] = ["hi"]
    _ = text_llm_call_sync(strings, feature="t")  # pyright: ignore[reportArgumentType]

    # The two marquee properties, guarded directly. These MUST be inline dict
    # literals — a pre-typed variable widens to dict[str, str] and would be
    # rejected for list-invariance instead, which is the `wire` case above and
    # says nothing about keys or roles. Written this way, widening `Message`
    # (e.g. `role: str`) makes the corresponding ignore unnecessary and fails
    # the gate via reportUnnecessaryTypeIgnoreComment — so the advertised
    # "unknown keys and mistyped roles are type errors" cannot silently regress.
    _ = structured_llm_call_sync([{"roel": "user", "content": "hi"}], _Out, feature="t")  # pyright: ignore[reportArgumentType]  # unknown key
    _ = structured_llm_call_sync([{"role": "usr", "content": "hi"}], _Out, feature="t")  # pyright: ignore[reportArgumentType]  # mistyped role


def _typecheck_streaming_tool_lane_rejects_compose() -> None:
    # Compose is rejected *at the signature*: ``tool_llm_call_stream`` takes no
    # ``output_schema``, so the decision is enforced by the type checker rather
    # than by a runtime raise. Under ``reportUnnecessaryTypeIgnoreComment`` this
    # ignore becomes a failing warning the moment someone adds the parameter —
    # which makes it a self-enforcing record of the decision, not a comment.
    tools = [ToolDefinition("lookup", "", {"type": "object"})]
    _ = tool_llm_call_stream("hi", tools, feature="t", output_schema=_Out)  # pyright: ignore[reportCallIssue, reportUnknownVariableType]
    _ = tool_llm_call_stream_sync("hi", tools, feature="t", output_schema=_Out)  # pyright: ignore[reportCallIssue, reportUnknownVariableType]


async def _typecheck_provider_member_accepted_on_every_lane() -> None:
    # A ``Provider`` member is a per-call ``provider=`` on every call function
    # and on ``LLMCallOptions``, built from the environment for that call.
    tools = [ToolDefinition("lookup", "", {"type": "object"})]
    for member in Provider:
        _ = assert_type(await structured_llm_call("hi", _Out, feature="t", provider=member), _Out)
        _ = assert_type(structured_llm_call_sync("hi", _Out, feature="t", provider=member), _Out)
        _ = assert_type(await text_llm_call("hi", feature="t", provider=member), str)
        _ = assert_type(text_llm_call_sync("hi", feature="t", provider=member), str)
        _ = text_llm_call_stream("hi", feature="t", provider=member)
        _ = text_llm_call_stream_sync("hi", feature="t", provider=member)
        _ = await tool_llm_call("hi", tools, feature="t", provider=member)
        _ = tool_llm_call_sync("hi", tools, feature="t", provider=member)
        _ = await tool_llm_call("hi", tools, feature="t", output_schema=_Out, provider=member)
        _ = tool_llm_call_sync("hi", tools, feature="t", output_schema=_Out, provider=member)
        _ = tool_llm_call_stream("hi", tools, feature="t", provider=member)
        _ = tool_llm_call_stream_sync("hi", tools, feature="t", provider=member)
        _ = LLMCallOptions(provider=member)
    _ = LLMCallOptions(provider=Provider.OPENAI)


def _typecheck_provider_string_rejected() -> None:
    # A provider name as a plain string is refused by the type as well as at
    # run time (a ``TypeError`` naming the member); each ignore fails the gate
    # if the parameter is ever widened to accept ``str``.
    _ = text_llm_call_sync("hi", feature="t", provider="openai")  # pyright: ignore[reportArgumentType]
    _ = LLMCallOptions(provider="openai")  # pyright: ignore[reportArgumentType]


async def _typecheck_decision_call_types() -> None:
    # The question mapping takes all three kinds, values typed as the union.
    questions: dict[str, DecisionQuestion] = {
        "spam": PredicateQuestion("Is it spam?"),
        "tone": ChoiceQuestion("Which tone?", [ChoiceOption("calm"), "angry", True]),
        "risk": ScoreQuestion("How risky?", [ScoreLevel("low"), "high"]),
    }
    google = GoogleProvider(api_key="k")
    result = assert_type(
        await decision_llm_call("text", questions, feature="t", provider=google), DecisionResult
    )
    _ = assert_type(
        decision_llm_call_sync("text", questions, feature="t", provider=google), DecisionResult
    )
    _ = assert_type(result.answers, Mapping[str, DecisionAnswer])
    answer = result.answers["spam"]
    if isinstance(answer, PredicateAnswer):
        _ = assert_type(answer.probability, float)
    elif isinstance(answer, ChoiceAnswer):
        _ = assert_type(answer.choice, str | bool)
        _ = assert_type(answer.confidence, float | None)
    else:
        _ = assert_type(answer, ScoreAnswer)
        _ = assert_type(answer.score, float)
    # The settings the call honours, directly and through options.
    for timeout in (None, 1.5, UNSET):
        _ = await decision_llm_call("text", questions, feature="t", timeout=timeout)
    _ = await decision_llm_call("text", questions, feature="t", model="gemini-decision-1")
    _ = await decision_llm_call("text", questions, feature="t", provider=Provider.GOOGLE)
    _ = await decision_llm_call("text", questions, feature="t", options=LLMCallOptions())

    # A decision fake is typed like the chat fake: a function of the request.
    def decide(request: DecisionRequest) -> DecisionReply:
        return DecisionReply({name: PredicateAnswer(0.5) for name in request.questions})

    _ = assert_type(install(decide=decide), llmkit.testing.FakeTransport)


def _typecheck_decision_call_rejects_chat_settings() -> None:
    # The chat-only settings are absent from the signature, so passing one is
    # a type error; each ignore fails the gate if the keyword is ever added.
    questions = {"spam": PredicateQuestion("Is it spam?")}
    _ = decision_llm_call_sync("x", questions, feature="t", temperature=0.0)  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # the rejected keyword is the point
    _ = decision_llm_call_sync("x", questions, feature="t", max_tokens=8)  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # the rejected keyword is the point
    _ = decision_llm_call_sync("x", questions, feature="t", reasoning_effort="low")  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # the rejected keyword is the point
    _ = decision_llm_call_sync("x", questions, feature="t", service_tier="flex")  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # the rejected keyword is the point
    _ = decision_llm_call_sync("x", questions, feature="t", cache=False)  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # the rejected keyword is the point
    # Questions are a mapping keyed by name, not a list; input is text only.
    _ = decision_llm_call_sync("x", [PredicateQuestion("Is it spam?")], feature="t")  # pyright: ignore[reportArgumentType]  # a list is not a mapping
    _ = decision_llm_call_sync([{"role": "user", "content": "x"}], questions, feature="t")  # pyright: ignore[reportArgumentType]  # messages are not text input


def test_typecheck_helpers_exist() -> None:
    # Reference the type-check-only helpers so they count as accessed. They are
    # analysed by basedpyright but never executed (they would need a configured
    # client and real credentials); their value is entirely in the type gate.
    for helper in (
        _typecheck_prompt_accepts_valid_shapes,
        _typecheck_reasoning_effort_accepts_values,
        _typecheck_temperature_accepts_none,
        _typecheck_cache_accepted_on_every_caching_lane,
        _typecheck_timeout_accepted_on_every_lane,
        _typecheck_prompt_rejects_invalid_shapes,
        _typecheck_streaming_tool_lane_rejects_compose,
        _typecheck_provider_member_accepted_on_every_lane,
        _typecheck_provider_string_rejected,
        _typecheck_decision_call_types,
        _typecheck_decision_call_rejects_chat_settings,
    ):
        assert callable(helper)


def test_public_types_are_exported_and_message_is_a_dict() -> None:
    assert "Message" in llmkit.__all__
    assert "ReasoningEffort" in llmkit.__all__
    assert "TextDeltaEvent" in llmkit.__all__
    assert "tool_llm_call_stream" in llmkit.__all__
    # Every call family has a sync form, the two streams included.
    assert "tool_llm_call_stream_sync" in llmkit.__all__
    assert "text_llm_call_stream_sync" in llmkit.__all__
    # A Message is a plain dict at runtime (TypedDict has no runtime identity).
    message: Message = {"role": "user", "content": "hi"}
    assert message["role"] == "user"
    assert message["content"] == "hi"


def test_the_decision_surface_is_exported() -> None:
    decision_names = {
        "decision_llm_call",
        "decision_llm_call_sync",
        "DecisionQuestion",
        "PredicateQuestion",
        "ChoiceQuestion",
        "ChoiceOption",
        "ScoreQuestion",
        "ScoreLevel",
        "DecisionAnswer",
        "PredicateAnswer",
        "ChoiceAnswer",
        "ChoiceProbability",
        "ScoreAnswer",
        "ScoreProbability",
        "DecisionResult",
        "DecisionRefusedError",
        "DecisionRouteUnsupportedError",
    }
    assert decision_names <= set(llmkit.__all__)
    for name in decision_names:
        assert getattr(llmkit, name) is not None, name
    testing_names = {"DecisionFake", "DecisionReply", "DecisionRequest", "REFUSED"}
    assert testing_names <= set(llmkit.testing.__all__)
