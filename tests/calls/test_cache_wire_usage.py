"""Cache-count extraction and stream snapshots at the LiteLLM boundary."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.types.utils import Delta, ModelResponse, ModelResponseStream, StreamingChoices, Usage

from llmkit import (
    NO_RETRY,
    Provider,
    ToolDefinition,
    capture_llm_records,
    make_provider,
    text_llm_call_stream,
    tool_llm_call_stream,
)
from llmkit._litellm import _wire_usage
from llmkit._transport import WireUsage


def _normalized_usage(write: int, read: int, prompt: int = 30) -> Usage:
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=3,
        total_tokens=prompt + 3,
        prompt_tokens_details={"cache_write_tokens": write, "cached_tokens": read},
        completion_tokens_details={"reasoning_tokens": 2},
    )


@pytest.mark.parametrize(("write", "read"), [(7, 5), (0, 0)])
def test_real_litellm_usage_preserves_cache_counts_and_existing_accounting(
    write: int, read: int
) -> None:
    usage = _wire_usage(ModelResponse(usage=_normalized_usage(write, read)))
    assert usage == WireUsage(30, 3, 33, 2, write, read)
    assert usage.counts() == (30, 3, 33)
    assert usage.debit() == 33


def test_absent_usage_and_absent_cache_details_stay_none() -> None:
    assert _wire_usage(SimpleNamespace()) == WireUsage()
    usage = _wire_usage(
        ModelResponse(usage=Usage(prompt_tokens=11, completion_tokens=3, total_tokens=14))
    )
    assert usage.cache_write_tokens is None
    assert usage.cached_read_tokens is None
    assert usage.counts() == (11, 3, 14)
    assert usage.debit() == 14


@pytest.mark.parametrize("invalid", [None, True, False, -1, "7", 7.0])
def test_invalid_cache_counts_are_not_reported(invalid: object) -> None:
    raw = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=11,
            completion_tokens=3,
            total_tokens=14,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
            prompt_tokens_details=SimpleNamespace(
                cache_write_tokens=invalid,
                cache_creation_tokens=invalid,
                cached_tokens=invalid,
            ),
            cache_creation_input_tokens=invalid,
            cache_read_input_tokens=invalid,
        )
    )
    assert _wire_usage(raw) == WireUsage(11, 3, 14, 2)


@pytest.mark.parametrize(
    ("primary", "creation", "expected_write", "expected_read"),
    [(0, 17, 0, 0), (3, 17, 3, 3), (None, 17, 17, 19), (None, None, 13, 19)],
)
def test_aliases_use_first_valid_count_without_adding_or_discarding_zero(
    primary: int | None, creation: int | None, expected_write: int, expected_read: int
) -> None:
    raw = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens_details=SimpleNamespace(
                cache_write_tokens=primary,
                cache_creation_tokens=creation,
                cached_tokens=primary,
            ),
            cache_creation_input_tokens=13,
            cache_read_input_tokens=19,
        )
    )
    usage = _wire_usage(raw)
    assert usage.cache_write_tokens == expected_write
    assert usage.cached_read_tokens == expected_read
    assert usage.counts() == (None, None, None)
    assert usage.debit() is None


def test_anthropic_normalization_includes_cache_counts_in_prompt_total() -> None:
    config = AnthropicConfig()
    base = {"input_tokens": 11, "output_tokens": 3}
    missing = config.calculate_usage(base, None)  # pyright: ignore[reportUnknownMemberType]  # test-helper — upstream adapter has an untyped optional argument
    zero = config.calculate_usage(  # pyright: ignore[reportUnknownMemberType]  # test-helper — upstream adapter has an untyped optional argument
        {**base, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}, None
    )
    assert missing.model_dump() == zero.model_dump()
    assert missing.model_fields_set == zero.model_fields_set
    for normalized in (missing, zero):
        usage = _wire_usage(ModelResponse(usage=normalized))
        assert usage.cache_write_tokens == 0
        assert usage.cached_read_tokens == 0

    reported = config.calculate_usage(  # pyright: ignore[reportUnknownMemberType]  # test-helper — upstream adapter has an untyped optional argument
        {**base, "cache_creation_input_tokens": 7, "cache_read_input_tokens": 5}, None
    )
    usage = _wire_usage(ModelResponse(usage=reported))
    assert usage.counts() == (23, 3, 26)
    assert usage.cache_write_tokens == 7
    assert usage.cached_read_tokens == 5
    assert usage.debit() == 26


@dataclass
class _Stream:
    chunks: list[ModelResponseStream]
    usage: Usage

    async def __aiter__(self) -> AsyncIterator[ModelResponseStream]:
        for chunk in self.chunks:
            yield chunk


@pytest.mark.parametrize("lane", ["text", "tool"])
@pytest.mark.parametrize("frame_usage", [True, False])
async def test_stream_uses_latest_usage_snapshot_or_wrapper_fallback(
    lane: str, frame_usage: bool
) -> None:
    chunks = [
        ModelResponseStream(
            choices=[StreamingChoices(index=0, delta=Delta(content="hello"), finish_reason="stop")]
        )
    ]
    if frame_usage:
        chunks.extend(
            [
                ModelResponseStream(choices=[], usage=_normalized_usage(4, 6, 20)),
                ModelResponseStream(choices=[], usage=_normalized_usage(7, 9, 30)),
            ]
        )
    stream = _Stream(chunks, _normalized_usage(70, 90, 300))

    async def complete(**_request: object) -> _Stream:
        return stream

    # A real provider gives every request-selecting trait an explicit value.
    provider = make_provider(Provider.OPENAI, api_key="fake")
    with (
        patch("llmkit._litellm.litellm.acompletion", side_effect=complete),
        capture_llm_records() as records,
    ):
        if lane == "text":
            _ = [
                item
                async for item in text_llm_call_stream(
                    "hi", feature="cache-stream", provider=provider, retry=NO_RETRY
                )
            ]
        else:
            _ = [
                item
                async for item in tool_llm_call_stream(
                    "hi",
                    [ToolDefinition("lookup", "Look up a value", {"type": "object"})],
                    feature="cache-stream",
                    provider=provider,
                    retry=NO_RETRY,
                )
            ]

    [record] = records
    assert record.error is None
    assert record.usage == {
        "prompt_tokens": 30 if frame_usage else 300,
        "completion_tokens": 3,
        "total_tokens": 33 if frame_usage else 303,
        "cache_write_tokens": 7 if frame_usage else 70,
        "cached_read_tokens": 9 if frame_usage else 90,
    }
