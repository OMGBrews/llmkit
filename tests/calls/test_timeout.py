"""Per-request timeouts merge once and survive every transport lane."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import patch

import litellm
import pytest

from llmkit import (
    UNSET,
    LLMCallOptions,
    PredicateAnswer,
    PredicateQuestion,
    ToolDefinition,
    Unset,
    calls,
)
from llmkit.options import resolve_call_args
from llmkit.providers import GoogleProvider, OpenAIProvider
from llmkit.testing import DecisionReply, DecisionRequest, Reply, TransportRequest, install
from tests._support import OkSchema

_TOOLS = [ToolDefinition("lookup", "", {"type": "object"})]
_LANES = (
    "text",
    "structured",
    "tool",
    "text_stream",
    "tool_stream",
    "text_stream_sync",
    "tool_stream_sync",
)


def test_signatures_expose_timeout() -> None:
    for surface in (
        calls.structured_llm_call,
        calls.structured_llm_call_sync,
        calls.text_llm_call,
        calls.text_llm_call_sync,
        calls.text_llm_call_stream,
        calls.text_llm_call_stream_sync,
        calls.tool_llm_call,
        calls.tool_llm_call_sync,
        calls.tool_llm_call_stream,
        calls.tool_llm_call_stream_sync,
        calls.decision_llm_call,
        calls.decision_llm_call_sync,
    ):
        assert "timeout" in inspect.signature(surface).parameters


@pytest.mark.parametrize(
    ("keyword", "option", "expected"),
    [(UNSET, UNSET, None), (UNSET, 4.0, 4.0), (1.5, 4.0, 1.5), (None, 4.0, None)],
)
def test_timeout_precedence(
    keyword: float | None | Unset, option: float | None | Unset, expected: float | None
) -> None:
    resolved = resolve_call_args(
        LLMCallOptions(timeout=option),
        timeout=keyword,
        temperature=UNSET,
        model=UNSET,
        max_tokens=UNSET,
        reasoning_effort=UNSET,
        retry=UNSET,
        provider=UNSET,
        cache=UNSET,
    )
    assert resolved.timeout == expected


async def _call(lane: str, timeout: float | None | Unset) -> None:
    provider = OpenAIProvider(api_key="k", model="gpt-4.1-mini")
    if lane == "text":
        assert await calls.text_llm_call("hi", feature="test", timeout=timeout, provider=provider)
    elif lane == "structured":
        parsed = await calls.structured_llm_call(
            "hi", OkSchema, feature="test", timeout=timeout, provider=provider
        )
        assert parsed.ok
    elif lane == "tool":
        _ = await calls.tool_llm_call(
            "hi", _TOOLS, feature="test", timeout=timeout, provider=provider
        )
    elif lane == "text_stream_sync":
        # Called inside ``asyncio.run``: a foreign loop, which the sync form
        # blocks per chunk while the stream runs on llmkit's sync loop.
        chunks = list(
            calls.text_llm_call_stream_sync(
                "hi", feature="test", timeout=timeout, provider=provider
            )
        )
        assert chunks == ["ok"]
    elif lane == "tool_stream_sync":
        events = list(
            calls.tool_llm_call_stream_sync(
                "hi", _TOOLS, feature="test", timeout=timeout, provider=provider
            )
        )
        assert events
    elif lane == "text_stream":
        chunks = [
            chunk
            async for chunk in calls.text_llm_call_stream(
                "hi", feature="test", timeout=timeout, provider=provider
            )
        ]
        assert chunks == ["ok"]
    else:
        events = [
            event
            async for event in calls.tool_llm_call_stream(
                "hi", _TOOLS, feature="test", timeout=timeout, provider=provider
            )
        ]
        assert events


@pytest.mark.parametrize("lane", _LANES)
@pytest.mark.parametrize("timeout", [UNSET, None, 0.0, 1.25])
@pytest.mark.parametrize("provider_timeout", [False, True])
def test_timeout_reaches_litellm_on_every_lane(
    lane: str, timeout: float | None | Unset, provider_timeout: bool
) -> None:
    """Only LiteLLM is stubbed: structured calls use the real instructor client."""
    captured: list[dict[str, object]] = []

    class _Stream:
        def __aiter__(self) -> AsyncIterator[object]:
            async def _iterate() -> AsyncIterator[object]:
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="ok", tool_calls=None),
                            finish_reason="stop",
                        )
                    ],
                    usage=None,
                )

            return _iterate()

    async def _fake_acompletion(**kwargs: object) -> object:
        captured.append(kwargs)
        if kwargs.get("stream"):
            return _Stream()
        return litellm.ModelResponse(
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": '{"ok": true}'},
                }
            ]
        )

    original = OpenAIProvider.completion_kwargs

    def _provider_kwargs(provider: OpenAIProvider) -> dict[str, object]:
        kwargs = original(provider)
        if provider_timeout:
            kwargs["timeout"] = 9.0
        return kwargs

    with (
        patch("llmkit._litellm.litellm.acompletion", _fake_acompletion),
        patch.object(OpenAIProvider, "completion_kwargs", _provider_kwargs),
    ):
        asyncio.run(_call(lane, timeout))
    assert len(captured) == 1
    assert captured[0]["messages"]
    if timeout is UNSET or timeout is None:
        if provider_timeout:
            assert captured[0]["timeout"] == 9.0
        else:
            assert "timeout" not in captured[0]
    else:
        assert captured[0]["timeout"] == timeout


@pytest.mark.parametrize("lane", ["text", "structured", "tool"])
def test_options_timeout_reaches_sync_fake_request(lane: str) -> None:
    with install(lambda _request: Reply.json(OkSchema(ok=True))) as installed:
        opts = LLMCallOptions(timeout=2.5)
        if lane == "text":
            _ = calls.text_llm_call_sync("hi", feature="test", options=opts)
        elif lane == "structured":
            _ = calls.structured_llm_call_sync("hi", OkSchema, feature="test", options=opts)
        else:
            _ = calls.tool_llm_call_sync("hi", _TOOLS, feature="test", options=opts)
    assert [request.timeout for request in installed.requests] == [2.5]


def test_fake_delay_past_the_timeout_times_out_and_is_retried() -> None:
    """The fake answers under llmkit's deadline: a late reply is cut off."""

    def _late_once(request: TransportRequest) -> Reply:
        return Reply.text("ok", delay=1.0 if request.attempt == 1 else 0.0)

    with install(_late_once) as installed:
        assert calls.text_llm_call_sync("hi", feature="test", timeout=0.01) == "ok"
    assert [request.timeout for request in installed.requests] == [0.01, 0.01]
    assert [request.attempt for request in installed.requests] == [1, 2]


# --- the decision call -----------------------------------------------------------

_QUESTIONS = {"ok": PredicateQuestion("Is it ok?")}


def _google() -> GoogleProvider:
    return GoogleProvider(api_key="k")


def _decision_response() -> object:
    """A stand-in for LiteLLM's decision response: one predicate answer."""
    return SimpleNamespace(
        answers=(SimpleNamespace(type="predicate", name="ok", probability=0.75),),
        usage=SimpleNamespace(input_tokens=3, output_tokens=0, total_tokens=3),
        _hidden_params={},
    )


async def _decide(lane: str, timeout: float | None | Unset) -> None:
    if lane == "decision":
        result = await calls.decision_llm_call(
            "hi", _QUESTIONS, feature="test", timeout=timeout, provider=_google()
        )
    else:
        # Called inside ``asyncio.run``: the sync form bridges to llmkit's loop.
        result = calls.decision_llm_call_sync(
            "hi", _QUESTIONS, feature="test", timeout=timeout, provider=_google()
        )
    assert result.answers["ok"] == PredicateAnswer(probability=0.75)


@pytest.mark.parametrize("lane", ["decision", "decision_sync"])
@pytest.mark.parametrize("timeout", [UNSET, None, 0.0, 1.25])
def test_timeout_reaches_litellm_on_the_decision_lanes(
    lane: str, timeout: float | None | Unset
) -> None:
    """Only ``litellm.adecisions`` is stubbed; the decision transport builds the request."""
    captured: list[dict[str, object]] = []

    async def _fake_adecisions(**kwargs: object) -> object:
        captured.append(kwargs)
        return _decision_response()

    with patch("llmkit._litellm.litellm.adecisions", _fake_adecisions):
        asyncio.run(_decide(lane, timeout))
    assert len(captured) == 1
    assert captured[0]["model"] == "gemini/gemini-decision-1"
    if timeout is UNSET or timeout is None:
        assert "timeout" not in captured[0]
    else:
        assert captured[0]["timeout"] == timeout


def test_options_timeout_reaches_the_decision_fake_request() -> None:
    def _decide_ok(_request: DecisionRequest) -> DecisionReply:
        return DecisionReply({"ok": PredicateAnswer(probability=0.5)})

    with install(decide=_decide_ok) as installed:
        _ = calls.decision_llm_call_sync(
            "hi",
            _QUESTIONS,
            feature="test",
            provider=_google(),
            options=LLMCallOptions(timeout=2.5),
        )
    assert [request.timeout for request in installed.decision_requests] == [2.5]


def test_a_late_decision_reply_times_out_and_is_retried() -> None:
    """The decision fake answers under llmkit's deadline, as the chat fake does."""

    def _late_once(request: DecisionRequest) -> DecisionReply:
        return DecisionReply(
            {"ok": PredicateAnswer(probability=0.5)},
            delay=1.0 if request.attempt == 1 else 0.0,
        )

    with install(decide=_late_once) as installed:
        result = calls.decision_llm_call_sync(
            "hi", _QUESTIONS, feature="test", provider=_google(), timeout=0.01
        )
    assert result.answers["ok"] == PredicateAnswer(probability=0.5)
    assert [request.timeout for request in installed.decision_requests] == [0.01, 0.01]
    assert [request.attempt for request in installed.decision_requests] == [1, 2]
