"""Instructor's wire options cannot change llmkit's validation or retry budgets."""

import pytest
from pydantic import BaseModel

from llmkit import (
    NO_RETRY,
    Provider,
    StructuredOutputError,
    TokenUsage,
    capture_llm_records,
    make_provider,
    structured_llm_call,
)
from llmkit.testing import Reply, install


class _Number(BaseModel):
    n: int


async def test_non_strict_wire_still_repairs_lax_only_json_without_patching_the_schema() -> None:
    """Passing strict=False to Instructor must not permit string-to-int coercion."""
    original_schema = _Number.model_json_schema()
    original_validator = _Number.model_validate_json
    replies = iter([Reply.text('{"n":"1"}'), Reply.text('{"n":2}')])
    with install(lambda _request: next(replies)) as fake:
        result = await structured_llm_call(
            "q",
            _Number,
            feature="compatibility",
            provider=make_provider(Provider.OPENAI, api_key="fake"),
            retry=NO_RETRY,
            schema_repairs=1,
        )
    assert type(result) is _Number
    assert result.n == 2
    assert [(request.attempt, request.repair) for request in fake.requests] == [
        (1, False),
        (1, True),
    ]
    assert _Number.model_json_schema() == original_schema
    assert _Number.model_validate_json == original_validator
    # Ordinary callers still control their schema's validation policy.
    assert _Number.model_validate_json('{"n":"1"}').n == 1


async def test_empty_choice_after_a_paid_repair_stops_and_keeps_both_usage_counts() -> None:
    """An empty repair response cannot spend the rest of the in-call allowance."""
    replies = iter(
        [
            Reply.text("not json", usage=TokenUsage(3, 2, 5), cost=0.001),
            Reply(no_choice=True, usage=TokenUsage(7, 4, 11), cost=0.002),
        ]
    )
    with (
        install(lambda _request: next(replies)) as fake,
        capture_llm_records() as records,
        pytest.raises(StructuredOutputError) as caught,
    ):
        _ = await structured_llm_call(
            "q",
            _Number,
            feature="compatibility",
            provider=make_provider(Provider.OPENAI, api_key="fake"),
            retry=NO_RETRY,
            schema_repairs=3,
        )
    assert [(request.attempt, request.repair) for request in fake.requests] == [
        (1, False),
        (1, True),
    ]
    assert "no choices" in str(caught.value)
    assert caught.value.raw_text is None
    assert caught.value.errors is None
    assert caught.value.usage is not None
    assert caught.value.usage.counts() == (10, 6, 16)
    # The cost is the in-call total over both paid sends, as the usage is.
    assert caught.value.approximate_cost == pytest.approx(0.003)
    [record] = records
    assert record.usage == {
        "prompt_tokens": 10,
        "completion_tokens": 6,
        "total_tokens": 16,
        "cache_write_tokens": None,
        "cached_read_tokens": None,
    }
