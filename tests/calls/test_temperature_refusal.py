"""A refused ``temperature`` is omitted once, and the record says so.

Some models take no sampling temperature: LiteLLM refuses ``temperature=0.0``
client-side on GPT-5 models whose reasoning effort is not ``none`` and on Claude
5.5-era models, a provider can refuse it server-side with an HTTP 400 when
LiteLLM's model map does not know the model, and OpenRouter, whose requests
always carry ``provider.require_parameters``, answers it with a 404 whose
routing failed at its ``Filter by Parameters`` step (named in the exception
text through LiteLLM 1.111, and only on ``exc.body`` from 1.112). The transport funnel
(``llmkit._litellm._acompletion``) re-issues such a request exactly once with
LiteLLM's per-call ``additional_drop_params=["temperature"]``, and every lane's
call record then shows ``temperature: None`` — what was sent, not what was asked.

The provider seam ``llmkit._litellm.litellm.acompletion`` is patched, so each
test runs the real lane, transport and funnel over a scripted LiteLLM. One test
instead runs the installed LiteLLM over a scripted HTTP reply, so the shape
LiteLLM gives OpenRouter's 404 is measured rather than written down here.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import cast, final
from unittest.mock import MagicMock, patch

import httpx
import instructor
import pytest
from litellm import exceptions as litellm_errors
from litellm.types.utils import ModelResponse

from llmkit import (
    NO_RETRY,
    UNSET,
    InMemoryLLMCache,
    OutputLimitError,
    Provider,
    RetryPolicy,
    ServiceUnavailableError,
    Unset,
    capture_llm_records,
    configure_llm_cache,
    make_provider,
)
from llmkit import calls as llm_calls
from llmkit.logging import LLMCallRecord
from tests._support import OkSchema

_CLIENT_REFUSAL = (
    "gpt-5-mini doesn't support temperature=0.0 while reasoning is active. Only "
    "temperature=1 is supported. To drop unsupported params set `litellm.drop_params = True`"
)


def _client_refusal() -> Exception:
    return litellm_errors.UnsupportedParamsError(
        message=_CLIENT_REFUSAL, llm_provider="openai", model="gpt-5-mini"
    )


def _server_refusal() -> Exception:
    return litellm_errors.BadRequestError(
        message="AnthropicException - `temperature` is not supported for this model.",
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )


# OpenRouter's answer when ``require_parameters`` filters out every endpoint,
# as LiteLLM 1.106.6 raised it for ``openai/gpt-6-luna`` with ``temperature=0``
# on 2026-11-03 (routing funnel trimmed). The body names no parameter.
_OPENROUTER_REFUSAL = (
    'OpenrouterException - {"error":{"message":"No endpoints found that can handle the '
    "requested parameters. To learn more about provider routing, visit: "
    'https://openrouter.ai/docs/guides/routing/provider-selection","code":404,'
    '"metadata":{"routing_funnel":[{"step":"Initial Endpoints","endpoint_count":8}],'
    '"failed_routing_step":"Filter by Parameters"}}}'
)


def _openrouter_refusal() -> Exception:
    return litellm_errors.NotFoundError(
        message=_OPENROUTER_REFUSAL, model="openrouter/openai/gpt-6-luna", llm_provider="openrouter"
    )


# The same refusal as LiteLLM 1.112 raises it: the exception text is only the
# body's ``message``, and the failed routing step survives on ``exc.body``.
_OPENROUTER_REFUSAL_MESSAGE = (
    "No endpoints found that can handle the requested parameters. To learn more about "
    "provider routing, visit: https://openrouter.ai/docs/guides/routing/provider-selection"
)


def _openrouter_error_body(failed_routing_step: str) -> dict[str, object]:
    return {
        "message": _OPENROUTER_REFUSAL_MESSAGE,
        "code": 404,
        "metadata": {
            "routing_funnel": [{"step": "Initial Endpoints", "endpoint_count": 8}],
            "failed_routing_step": failed_routing_step,
        },
    }


def _openrouter_refusal_in_body(
    failed_routing_step: str = "Filter by Parameters", llm_provider: str = "openrouter"
) -> Exception:
    error = litellm_errors.NotFoundError(
        message=f"NotFoundError: OpenrouterException - {_OPENROUTER_REFUSAL_MESSAGE}",
        model="openrouter/openai/gpt-6-luna",
        llm_provider=llm_provider,
    )
    # Assigned, not passed: the floor LiteLLM's NotFoundError takes no ``body``.
    error.body = _openrouter_error_body(failed_routing_step)
    return error


def _response(content: str) -> ModelResponse:
    resp = ModelResponse(
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ]
    )
    resp._hidden_params = {}  # mirror litellm's cost-lookup attribute
    return resp


@final
class _Chunk:
    """A stream frame carrying one text delta, in the loose shape LiteLLM yields."""

    def __init__(self, content: str | None, finish_reason: str | None = None) -> None:
        delta = MagicMock()
        delta.content = content
        delta.tool_calls = None
        choice = MagicMock()
        choice.delta = delta
        choice.finish_reason = finish_reason
        self.choices = [choice]
        self.usage = None
        self._hidden_params: dict[str, object] = {}


@final
class _Stream:
    def __init__(self, chunks: list[_Chunk]) -> None:
        self._chunks = chunks
        self.usage = None
        self._hidden_params: dict[str, object] = {}

    def __aiter__(self) -> AsyncIterator[_Chunk]:
        async def _gen() -> AsyncIterator[_Chunk]:
            for chunk in self._chunks:
                yield chunk

        return _gen()


def _provider(**completion_kwargs: object) -> MagicMock:
    """A provider double with every attribute the five lanes and the cache read."""
    provider = MagicMock()
    provider.name = "OpenAI"
    provider.model = "gpt-5-mini"
    provider.completion_kwargs = MagicMock(return_value={"api_key": "k", **completion_kwargs})
    provider.native_kwargs = MagicMock(return_value={})
    provider.instructor_mode = instructor.Mode.JSON_SCHEMA
    provider.litellm_model = MagicMock(return_value="openai/gpt-5-mini")
    provider.reasoning_effort = None
    provider.strict_json_schema = False
    provider.single_tool_call_per_schema = False
    provider.supports_tool_choice = True
    provider.reasoning_kwargs = MagicMock(return_value={})
    return provider


@final
class _ScriptedLiteLLM:
    """Raise the scripted errors in order, then answer; record every request."""

    def __init__(self, *errors: Exception, stream: bool = False, content: str = "ok") -> None:
        self.errors: list[Exception] = list(errors)
        self.requests: list[dict[str, object]] = []
        self._stream: bool = stream
        self._content: str = content

    async def __call__(self, **request: object) -> object:
        self.requests.append(request)
        if self.errors:
            raise self.errors.pop(0)
        if self._stream:
            return _Stream([_Chunk(self._content), _Chunk(None, finish_reason="stop")])
        return _response(self._content)


_Temperature = float | None | Unset


async def _text(
    provider: MagicMock, temperature: _Temperature = UNSET, retry: RetryPolicy | Unset = UNSET
) -> None:
    _ = await llm_calls.text_llm_call(
        "hi", feature="t", provider=provider, temperature=temperature, retry=retry
    )


async def _structured(
    provider: MagicMock, temperature: _Temperature = UNSET, retry: RetryPolicy | Unset = UNSET
) -> None:
    _ = await llm_calls.structured_llm_call(
        "hi", OkSchema, feature="t", provider=provider, temperature=temperature, retry=retry
    )


async def _tool(
    provider: MagicMock, temperature: _Temperature = UNSET, retry: RetryPolicy | Unset = UNSET
) -> None:
    _ = await llm_calls.tool_llm_call(
        "hi", [], feature="t", provider=provider, temperature=temperature, retry=retry
    )


async def _text_stream(
    provider: MagicMock, temperature: _Temperature = UNSET, retry: RetryPolicy | Unset = UNSET
) -> None:
    async for _chunk in llm_calls.text_llm_call_stream(
        "hi", feature="t", provider=provider, temperature=temperature, retry=retry
    ):
        pass


async def _tool_stream(
    provider: MagicMock, temperature: _Temperature = UNSET, retry: RetryPolicy | Unset = UNSET
) -> None:
    async for _event in llm_calls.tool_llm_call_stream(
        "hi", [], feature="t", provider=provider, temperature=temperature, retry=retry
    ):
        pass


_Lane = Callable[..., Awaitable[None]]

_LANES: list[tuple[str, _Lane, bool, str]] = [
    ("text", _text, False, "ok"),
    ("structured", _structured, False, '{"ok": true}'),
    ("tool", _tool, False, "ok"),
    ("text_stream", _text_stream, True, "ok"),
    ("tool_stream", _tool_stream, True, "ok"),
]
_LANE_PARAMS = [
    pytest.param(lane, stream, content, id=name) for name, lane, stream, content in _LANES
]


async def _run(
    lane: _Lane, fake: _ScriptedLiteLLM, provider: MagicMock | None = None, **kwargs: object
) -> list[LLMCallRecord]:
    with (
        patch("llmkit._litellm.litellm.acompletion", side_effect=fake.__call__),
        capture_llm_records() as records,
    ):
        await lane(provider if provider is not None else _provider(), **kwargs)
    return records


# --- (a)/(b) the refusal is absorbed on every lane --------------------------


@pytest.mark.parametrize(
    "refusal",
    [_client_refusal, _server_refusal, _openrouter_refusal, _openrouter_refusal_in_body],
    ids=["client", "server", "openrouter", "openrouter-body"],
)
@pytest.mark.parametrize(("lane", "stream", "content"), _LANE_PARAMS)
async def test_refused_temperature_is_dropped_once_and_recorded_as_none(
    lane: _Lane, stream: bool, content: str, refusal: Callable[[], Exception]
) -> None:
    fake = _ScriptedLiteLLM(refusal(), stream=stream, content=content)

    [record] = await _run(lane, fake, temperature=0.0)

    refused, reissued = fake.requests
    assert "additional_drop_params" not in refused
    assert reissued["additional_drop_params"] == ["temperature"]
    # Only the named parameter differs: LiteLLM, not llmkit, removes the key.
    assert reissued["temperature"] == 0.0
    assert {k: v for k, v in reissued.items() if k != "additional_drop_params"} == refused
    assert record.error is None
    assert record.temperature is None


async def test_the_installed_litellm_reports_openrouters_parameter_filter_recognisably() -> None:
    """OpenRouter's 404, mapped by the installed LiteLLM, still gets the one re-issue.

    The scripted refusals above fix the exception's shape by hand, so they
    cannot notice LiteLLM changing it: 1.112 moved the failed routing step out
    of the exception text and the re-issue silently stopped (seen live
    2026-12-07). Here only the HTTP reply is scripted, with the body OpenRouter
    sent that day (routing funnel trimmed), and LiteLLM builds the exception.
    """
    sent: list[dict[str, object]] = []

    async def _openrouter(
        _self: httpx.AsyncClient, request: httpx.Request, **_kwargs: object
    ) -> httpx.Response:
        body = cast("dict[str, object]", json.loads(request.content))
        sent.append(body)
        if "temperature" in body:
            refusal = {"error": _openrouter_error_body("Filter by Parameters")}
            return httpx.Response(404, json=refusal, request=request)
        answer = {
            "id": "gen-1",
            "object": "chat.completion",
            "created": 1,
            "model": "openai/gpt-6-luna",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        }
        return httpx.Response(200, json=answer, request=request)

    provider = make_provider(Provider.OPENROUTER, model="openai/gpt-6-luna", api_key="k")
    with (
        patch.object(httpx.AsyncClient, "send", _openrouter),
        capture_llm_records() as records,
    ):
        text = await llm_calls.text_llm_call(
            "hi", feature="t", provider=provider, temperature=0.0, retry=NO_RETRY
        )

    assert text == "ok"
    refused, reissued = sent
    assert refused["temperature"] == 0.0
    assert "temperature" not in reissued
    [record] = records
    assert record.error is None
    assert record.temperature is None


@pytest.mark.parametrize(("lane", "stream", "content"), _LANE_PARAMS)
async def test_accepted_temperature_is_recorded_as_sent(
    lane: _Lane, stream: bool, content: str
) -> None:
    fake = _ScriptedLiteLLM(stream=stream, content=content)

    [record] = await _run(lane, fake, temperature=0.0)

    assert len(fake.requests) == 1
    assert record.temperature == 0.0


# --- (c) anything else is not re-issued -------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            litellm_errors.BadRequestError(
                message="max_tokens is too large", model="m", llm_provider="openai"
            ),
            id="400-other-param",
        ),
        pytest.param(
            litellm_errors.RateLimitError(
                message="temperature-heavy traffic", llm_provider="openai", model="m"
            ),
            id="429",
        ),
        pytest.param(
            litellm_errors.NotFoundError(
                message='OpenrouterException - {"error":{"message":"No endpoints found for '
                + 'google/gemini-2.0-flash-001.","code":404}}',
                model="openrouter/google/gemini-2.0-flash-001",
                llm_provider="openrouter",
            ),
            id="openrouter-404-retired-model",
        ),
        pytest.param(
            litellm_errors.NotFoundError(
                message=_OPENROUTER_REFUSAL, model="m", llm_provider="openai"
            ),
            id="404-filter-marker-other-provider",
        ),
        pytest.param(
            _openrouter_refusal_in_body(failed_routing_step="Filter by Regional Surcharge"),
            id="openrouter-404-body-names-another-step",
        ),
        pytest.param(
            _openrouter_refusal_in_body(llm_provider="openai"),
            id="404-body-filter-marker-other-provider",
        ),
    ],
)
async def test_other_errors_are_not_reissued(error: Exception) -> None:
    fake = _ScriptedLiteLLM(error)

    with pytest.raises(type(error)):
        _ = await _run(_text, fake, temperature=0.0, retry=NO_RETRY)

    assert len(fake.requests) == 1


async def test_a_503_naming_temperature_is_not_reissued_and_is_still_normalised() -> None:
    fake = _ScriptedLiteLLM(
        litellm_errors.ServiceUnavailableError(
            message="temperature service down", llm_provider="openai", model="m"
        )
    )

    with pytest.raises(ServiceUnavailableError):
        _ = await _run(_text, fake, temperature=0.0, retry=NO_RETRY)

    assert len(fake.requests) == 1


@pytest.mark.parametrize(
    "refusal",
    [_client_refusal, _openrouter_refusal, _openrouter_refusal_in_body],
    ids=["client", "openrouter", "openrouter-body"],
)
async def test_a_request_without_temperature_is_not_reissued(
    refusal: Callable[[], Exception],
) -> None:
    error = refusal()
    fake = _ScriptedLiteLLM(error)

    with pytest.raises(type(error)):
        _ = await _run(_text, fake, retry=NO_RETRY)

    assert len(fake.requests) == 1
    assert "temperature" not in fake.requests[0]


async def test_a_host_drop_list_is_extended_not_replaced() -> None:
    fake = _ScriptedLiteLLM(_client_refusal())

    _ = await _run(_text, fake, _provider(additional_drop_params=["top_p"]), temperature=0.0)

    assert fake.requests[1]["additional_drop_params"] == ["top_p", "temperature"]


@pytest.mark.parametrize(
    "refusal",
    [_client_refusal, _openrouter_refusal, _openrouter_refusal_in_body],
    ids=["client", "openrouter", "openrouter-body"],
)
async def test_a_request_already_dropping_temperature_is_not_reissued(
    refusal: Callable[[], Exception],
) -> None:
    error = refusal()
    fake = _ScriptedLiteLLM(error)

    with pytest.raises(type(error)):
        _ = await _run(
            _text,
            fake,
            _provider(additional_drop_params=["temperature"]),
            temperature=0.0,
            retry=NO_RETRY,
        )

    assert len(fake.requests) == 1


# --- (d) a failing re-issue surfaces the original refusal --------------------


@pytest.mark.parametrize(("lane", "stream", "content"), _LANE_PARAMS)
async def test_a_failing_reissue_raises_the_original_refusal(
    lane: _Lane, stream: bool, content: str
) -> None:
    original = _client_refusal()
    second = litellm_errors.BadRequestError(message="still no", model="m", llm_provider="openai")
    fake = _ScriptedLiteLLM(original, second, stream=stream, content=content)

    with (
        patch("llmkit._litellm.litellm.acompletion", side_effect=fake.__call__),
        capture_llm_records() as records,
        pytest.raises(Exception) as raised,
    ):
        await lane(_provider(), temperature=0.0, retry=NO_RETRY)

    # instructor wraps a permanent error on the structured lane; the refusal
    # it wraps is still the original one, carrying the second as context.
    surfaced: BaseException | None = raised.value
    while surfaced is not None and surfaced is not original:
        surfaced = surfaced.__cause__ or surfaced.__context__
    assert surfaced is original
    assert original.__context__ is second
    assert len(fake.requests) == 2
    [record] = records
    assert record.error is not None
    assert record.temperature == 0.0


# --- (e) a cache hit records the requested value -----------------------------


@pytest.mark.parametrize(
    "lane", [pytest.param(_text, id="text"), pytest.param(_text_stream, id="text_stream")]
)
async def test_a_cache_hit_after_a_dropped_call_records_the_requested_value(
    lane: _Lane,
) -> None:
    configure_llm_cache(InMemoryLLMCache())
    try:
        provider = _provider()
        fake = _ScriptedLiteLLM(_client_refusal(), stream=lane is _text_stream)
        with (
            patch("llmkit._litellm.litellm.acompletion", side_effect=fake.__call__),
            capture_llm_records() as records,
        ):
            await lane(provider, temperature=0.0)
            await lane(provider, temperature=0.0)
    finally:
        configure_llm_cache(None)

    paid, hit = records
    assert (paid.cache_hit, paid.temperature) == (False, None)
    assert (hit.cache_hit, hit.temperature) == (True, 0.0)
    assert len(fake.requests) == 2


# --- The stamp never leaks across calls --------------------------------------


async def test_a_concurrent_call_does_not_see_another_calls_drop() -> None:
    """Each task has its own context: a drop in one never reaches the other's record."""
    dropping = _ScriptedLiteLLM(_client_refusal())
    accepting = _ScriptedLiteLLM()

    async def _route(**request: object) -> object:
        fake = dropping if request["temperature"] == 0.0 else accepting
        return await fake(**request)

    with (
        patch("llmkit._litellm.litellm.acompletion", side_effect=_route),
        capture_llm_records() as records,
    ):
        _ = await asyncio.gather(
            _text(_provider(), temperature=0.0), _text(_provider(), temperature=0.7)
        )

    assert sorted((r.temperature for r in records), key=lambda t: t is not None) == [None, 0.7]


@pytest.mark.parametrize("lane", [_text, _text_stream], ids=["text", "text_stream"])
async def test_a_truncated_text_attempt_records_the_temperature_sent(lane: _Lane) -> None:
    """A length truncation raises after the refused temperature was dropped,
    and the record still shows what was sent."""
    requests: list[dict[str, object]] = []

    async def _acompletion(**request: object) -> object:
        requests.append(request)
        if len(requests) == 1:
            raise _client_refusal()
        if lane is _text_stream:
            return _Stream([_Chunk("cut"), _Chunk(None, finish_reason="length")])
        response = _response("cut")
        response.choices[0].finish_reason = "length"
        return response

    with (
        patch("llmkit._litellm.litellm.acompletion", side_effect=_acompletion),
        capture_llm_records() as records,
        pytest.raises(OutputLimitError),
    ):
        await lane(_provider(), temperature=0.0, retry=NO_RETRY)
    assert len(requests) == 2
    [record] = records
    assert record.temperature is None
    assert record.partial_text == "cut"


# --- (e) the drop is reported, once per model --------------------------------

_DROP_LOGGER = "llmkit._litellm"


def _drop_logs(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records if r.name == _DROP_LOGGER and "refused temperature" in r.message
    ]


@pytest.mark.parametrize(("lane", "stream", "content"), _LANE_PARAMS)
async def test_a_dropped_temperature_warns_naming_model_and_value(
    lane: _Lane, stream: bool, content: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=_DROP_LOGGER)
    fake = _ScriptedLiteLLM(_client_refusal(), stream=stream, content=content)

    _ = await _run(lane, fake, temperature=0.0)

    [log] = _drop_logs(caplog)
    assert log.levelno == logging.WARNING
    assert str(fake.requests[0]["model"]) in log.message
    assert "temperature=0.0" in log.message


async def test_a_second_drop_for_the_same_model_logs_at_debug(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=_DROP_LOGGER)

    _ = await _run(_text, _ScriptedLiteLLM(_client_refusal()), temperature=0.0)
    _ = await _run(_text, _ScriptedLiteLLM(_client_refusal()), temperature=0.0)

    assert [r.levelno for r in _drop_logs(caplog)] == [logging.WARNING, logging.DEBUG]


async def test_each_model_gets_its_own_warning(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=_DROP_LOGGER)

    _ = await _run(_text, _ScriptedLiteLLM(_client_refusal()), temperature=0.0)
    other = _provider()
    other.litellm_model = MagicMock(return_value="openai/other-model")
    _ = await _run(_text, _ScriptedLiteLLM(_client_refusal()), other, temperature=0.0)

    logs = _drop_logs(caplog)
    assert [r.levelno for r in logs] == [logging.WARNING, logging.WARNING]
    assert logs[0].message != logs[1].message


async def test_an_accepted_temperature_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=_DROP_LOGGER)

    _ = await _run(_text, _ScriptedLiteLLM(), temperature=0.0)

    assert _drop_logs(caplog) == []


async def test_a_failing_reissue_does_not_report_a_drop(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=_DROP_LOGGER)
    second = litellm_errors.BadRequestError(message="still no", model="m", llm_provider="openai")
    fake = _ScriptedLiteLLM(_client_refusal(), second)

    with pytest.raises(litellm_errors.UnsupportedParamsError):
        _ = await _run(_text, fake, temperature=0.0, retry=NO_RETRY)

    assert _drop_logs(caplog) == []
