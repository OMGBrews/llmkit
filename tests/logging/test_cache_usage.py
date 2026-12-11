"""Aggregate provider-cache counts survive calls, repairs and log delivery.

These tests drive the public fake transport through real call machinery,
including Instructor on the structured lane. Extraction from normalized
LiteLLM objects is tested separately; the fake must expose the same public
usage fields without changing local response-cache accounting.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from instructor.core.exceptions import InstructorRetryException

from llmkit import (
    NO_RETRY,
    ContentFilterError,
    InMemoryLLMCache,
    LocalYamlLogSink,
    OutputLimitError,
    Provider,
    StructuredOutputError,
    TokenUsage,
    ToolCallResult,
    capture_llm_records,
    configure_llm_cache,
    make_provider,
    structured_llm_call,
)
from llmkit.testing import Reply, TransportRequest, install, timeout_error
from tests._support import OkSchema
from tests.logging._record_disk import (
    FAMILIES,
    Family,
    call,
    read_disk,
    settle,
    sink_installed,
)


def _usage(write: int | None = 7, read: int | None = 5) -> TokenUsage:
    return TokenUsage(23, 3, 26, cache_write_tokens=write, cached_read_tokens=read)


def _expected(write: int | None = 7, read: int | None = 5) -> dict[str, int | None]:
    return {
        "prompt_tokens": 23,
        "completion_tokens": 3,
        "total_tokens": 26,
        "cache_write_tokens": write,
        "cached_read_tokens": read,
    }


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(("write", "read"), [(7, 5), (0, 0), (None, None), (None, 5)])
async def test_cache_counts_reach_every_call_record_and_yaml(
    tmp_path: Path, family: Family, write: int | None, read: int | None
) -> None:
    reply = Reply.text('{"ok": true}', usage=_usage(write, read))
    with (
        install(lambda _request: reply),
        sink_installed(LocalYamlLogSink(tmp_path)),
        capture_llm_records() as records,
    ):
        result = await call(family, label="cache-counts")
        _ = await settle()

    [record] = records
    assert record.error is None
    assert record.usage == _expected(write, read)
    [disk] = read_disk(tmp_path)
    assert disk.body["usage"] == record.usage
    assert "usage" not in disk.index
    if family == "tool":
        assert isinstance(result, ToolCallResult)
        assert result.usage == _usage(write, read)
    elif family == "tool_stream":
        assert isinstance(result, list)
        terminal = cast("list[object]", result)[-1]
        assert isinstance(terminal, ToolCallResult)
        assert terminal.usage == _usage(write, read)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
async def test_paid_error_records_keep_cache_counts(family: Family, finish_reason: str) -> None:
    reply = Reply.text('{"ok": true}', finish_reason=finish_reason, usage=_usage())
    error = OutputLimitError if finish_reason == "length" else ContentFilterError
    with (
        install(lambda _request: reply),
        capture_llm_records() as records,
        pytest.raises(error),
    ):
        _ = await call(family, label="cache-counts-error")

    [record] = records
    assert record.error is not None
    assert record.usage == _expected()


@pytest.mark.parametrize("family", ("structured", "text", "text_stream"))
async def test_local_cache_hits_do_not_repeat_provider_cache_counts(family: Family) -> None:
    configure_llm_cache(InMemoryLLMCache())
    reply = Reply.text('{"ok": true}', usage=_usage())
    with install(lambda _request: reply) as fake, capture_llm_records() as records:
        _ = await call(family, label="cached-answer")
        _ = await call(family, label="cached-answer")

    assert len(fake.requests) == 1
    [paid, hit] = records
    assert paid.usage == _expected()
    assert not paid.cache_hit
    assert hit.cache_hit
    assert hit.usage is None
    assert hit.approximate_cost == 0.0


@pytest.mark.parametrize("terminal", ["success", "invalid", "empty"])
async def test_structured_repairs_accumulate_cache_counts_once(terminal: str) -> None:
    """Different counts on each paid response catch last-response-only copies."""
    second_usage = TokenUsage(13, 2, 15, cache_write_tokens=0, cached_read_tokens=8)
    second = (
        Reply(no_choice=True, usage=second_usage)
        if terminal == "empty"
        else Reply.text('{"ok": true}' if terminal == "success" else "bad", usage=second_usage)
    )
    replies = iter([Reply.text("bad", usage=_usage()), second])
    with install(lambda _request: next(replies)) as fake, capture_llm_records() as records:
        if terminal == "success":
            result = await structured_llm_call(
                "hi",
                OkSchema,
                feature="cache-repair",
                retry=NO_RETRY,
                schema_repairs=1,
                provider=make_provider(Provider.OPENAI, api_key="fake"),
            )
            assert result.ok
        else:
            with pytest.raises(StructuredOutputError):
                _ = await structured_llm_call(
                    "hi",
                    OkSchema,
                    feature="cache-repair",
                    retry=NO_RETRY,
                    schema_repairs=1,
                    provider=make_provider(Provider.OPENAI, api_key="fake"),
                )

    assert [request.repair for request in fake.requests] == [False, True]
    [record] = records
    assert record.usage == {
        "prompt_tokens": 36,
        "completion_tokens": 5,
        "total_tokens": 41,
        "cache_write_tokens": 7,
        "cached_read_tokens": 13,
    }


@pytest.mark.parametrize("ordinary_counts", [True, False])
async def test_structured_repair_transport_failure_retains_paid_cache_counts(
    ordinary_counts: bool,
) -> None:
    paid_usage = (
        _usage()
        if ordinary_counts
        else TokenUsage(None, None, None, cache_write_tokens=7, cached_read_tokens=5)
    )

    def answer(request: TransportRequest) -> Reply:
        if request.repair:
            raise timeout_error()
        return Reply.text("bad", usage=paid_usage)

    with (
        install(answer) as fake,
        capture_llm_records() as records,
        pytest.raises(InstructorRetryException),
    ):
        _ = await structured_llm_call(
            "hi",
            OkSchema,
            feature="cache-repair-transport",
            retry=NO_RETRY,
            schema_repairs=1,
            provider=make_provider(Provider.OPENAI, api_key="fake"),
        )

    assert [request.repair for request in fake.requests] == [False, True]
    [record] = records
    assert record.error is not None
    assert record.usage == {
        "prompt_tokens": 23 if ordinary_counts else None,
        "completion_tokens": 3 if ordinary_counts else None,
        "total_tokens": 26 if ordinary_counts else None,
        "cache_write_tokens": 7,
        "cached_read_tokens": 5,
    }


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((None, None), (None, None), (None, None)),
        ((None, None), (7, 5), (7, 5)),
        ((7, 5), (None, None), (7, 5)),
        ((None, 0), (0, None), (0, 0)),
    ],
)
async def test_structured_repairs_sum_only_reported_cache_counts(
    first: tuple[int | None, int | None],
    second: tuple[int | None, int | None],
    expected: tuple[int | None, int | None],
) -> None:
    replies = iter(
        [
            Reply.text("bad", usage=_usage(*first)),
            Reply.text('{"ok": true}', usage=_usage(*second)),
        ]
    )
    with install(lambda _request: next(replies)), capture_llm_records() as records:
        _ = await structured_llm_call(
            "hi",
            OkSchema,
            feature="cache-repair-absent",
            retry=NO_RETRY,
            schema_repairs=1,
            provider=make_provider(Provider.OPENAI, api_key="fake"),
        )

    [record] = records
    assert record.usage == {
        "prompt_tokens": 46,
        "completion_tokens": 6,
        "total_tokens": 52,
        "cache_write_tokens": expected[0],
        "cached_read_tokens": expected[1],
    }
