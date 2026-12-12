"""Cancellation during a provider wait must never await record delivery."""

import asyncio
from collections.abc import AsyncIterator
from typing import cast
from unittest.mock import patch

import pytest

from llmkit import capture_llm_records
from llmkit._transport import CallContext, WireChunk
from llmkit.capture import submit_record_call
from llmkit.testing import _Double, install
from tests.logging._record_disk import Family, call, fake_answer


@pytest.mark.parametrize("family", ["text_stream", "tool_stream"])
@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("deadline", ["timeout", "wait_for"])
async def test_host_deadline_during_stream(family: Family, partial: bool, deadline: str) -> None:
    async def stall(_self: _Double, _call: CallContext) -> AsyncIterator[WireChunk]:
        if partial:
            yield WireChunk(text="part")
        await asyncio.sleep(30)

    module = "llmkit.calls.stream" if family == "text_stream" else "llmkit.calls.tool_stream"
    with (
        install(fake_answer),
        patch.object(_Double, "stream", stall),
        capture_llm_records() as records,
        patch(f"{module}.submit_record_call", wraps=submit_record_call) as submit,
        patch(f"{module}.record_call_async") as deliver,
        pytest.raises(TimeoutError),
    ):
        if deadline == "timeout":
            async with asyncio.timeout(0.05):
                _ = await call(family, label="deadline")
        else:
            _ = await asyncio.wait_for(call(family, label="deadline"), timeout=0.05)

    (record,) = records
    assert record.error == "CancelledError"
    assert (record.first_chunk_ms is not None) == partial
    response = cast(str | dict[str, object], record.response)
    if family == "text_stream":
        assert response == ("part" if partial else "")
    else:
        assert response == {"text": "part" if partial else None, "tool_calls": []}
    submit.assert_called_once_with(record)
    deliver.assert_not_called()
