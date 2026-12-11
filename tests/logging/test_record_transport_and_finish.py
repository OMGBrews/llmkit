"""What answered an attempt, and the mapped finish reason it received.

``transport`` separates records a :mod:`llmkit.testing` fake answered from
real provider calls; ``finish_reason`` keeps LiteLLM's mapped reason beside
``native_finish_reason``, so an answer the provider did not finish normally
(no choice at all, or a reason the lane did not expect) no longer reads as a
plain clean ``ok``. The record matrix (``test_record_matrix.py``) pins both
keys on every lane and outcome; these tests pin the cases it does not reach.
"""

from __future__ import annotations

import pickle
from typing import cast
from unittest.mock import patch

import pytest
from litellm.types.utils import Choices, Message, ModelResponse

from llmkit import (
    NO_RETRY,
    LLMCallRecord,
    StructuredOutputError,
    capture_llm_records,
    structured_llm_call,
    text_llm_call,
)
from llmkit.testing import Reply, install
from tests._support import OkSchema
from tests.logging._record_disk import Family, call


async def _text_record(reply: Reply) -> LLMCallRecord:
    with install(lambda _r: reply), capture_llm_records() as records:
        _ = await text_llm_call("hi", feature="finish", label="text")
    [record] = records
    return record


async def test_a_clean_text_answer_records_stop() -> None:
    record = await _text_record(Reply.text("ok"))
    response = cast("object", record.response)
    assert (record.error, record.finish_reason, response) == (None, "stop", "ok")


async def test_a_no_choice_text_answer_records_no_reason() -> None:
    """The degenerate response reads as an empty ``ok`` answer; the missing
    reason is what tells it apart from a clean one."""
    record = await _text_record(Reply(no_choice=True))
    response = cast("object", record.response)
    assert (record.error, record.finish_reason, response) == (None, None, "")


@pytest.mark.parametrize("family", ["text", "text_stream"])
async def test_an_unexpected_reason_on_a_text_lane_is_recorded(family: Family) -> None:
    """``tool_calls`` is not a reason a text call expects; the call still
    succeeds, and the record says what the provider reported."""
    with (
        install(lambda _r: Reply.text("ok", finish_reason="tool_calls")),
        capture_llm_records() as records,
    ):
        _ = await call(family, label="unexpected")
    [record] = records
    assert record.error is None
    assert record.finish_reason == "tool_calls"


async def test_a_structured_answer_with_no_choice_records_no_reason() -> None:
    with (
        install(lambda _r: Reply(no_choice=True)),
        capture_llm_records() as records,
        pytest.raises(StructuredOutputError) as raised,
    ):
        _ = await structured_llm_call(
            "hi", OkSchema, feature="finish", label="none", retry=NO_RETRY
        )
    assert raised.value.finish_reason is None
    assert [r.finish_reason for r in records] == [None]


async def test_a_structured_validation_failure_carries_the_reason() -> None:
    """The rejected completion's mapped reason is on the error and the record,
    and survives a pickle round trip with the error's other fields."""
    with (
        install(lambda _r: Reply.text("not json")),
        capture_llm_records() as records,
        pytest.raises(StructuredOutputError) as raised,
    ):
        _ = await structured_llm_call(
            "hi", OkSchema, feature="finish", label="invalid", retry=NO_RETRY
        )
    assert raised.value.finish_reason == "stop"
    restored = cast("object", pickle.loads(pickle.dumps(raised.value)))
    assert isinstance(restored, StructuredOutputError)
    assert restored.finish_reason == "stop"
    assert [r.finish_reason for r in records] == ["stop"]


async def test_records_built_under_a_fake_say_so() -> None:
    record = await _text_record(Reply.text("ok"))
    assert record.transport == "fake"


async def test_a_provider_answer_records_provider_and_its_reason() -> None:
    """With no fake installed the attempt reaches LiteLLM, patched at its
    boundary here, and the record names the provider transport and the
    reason LiteLLM mapped."""
    response = ModelResponse(
        choices=[Choices(finish_reason="stop", index=0, message=Message(content="ok"))]
    )

    async def acompletion(**_kwargs: object) -> ModelResponse:
        return response

    with (
        patch("llmkit._litellm.litellm.acompletion", side_effect=acompletion),
        capture_llm_records() as records,
    ):
        text = await text_llm_call("hi", feature="finish", label="provider")
    [record] = records
    assert text == "ok"
    assert (record.transport, record.finish_reason) == ("provider", "stop")
