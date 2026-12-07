"""Omitted sampling stays absent through both real LiteLLM Gemini body transforms.

The call-boundary half lives in tests/calls/test_temperature.py. These tests
cover the downstream seam that used to inject 1.0, including the exact
LiteLLM floor. Explicit values and a captured deprecation message are positive
controls for the body and logger observations respectively.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Literal, cast

import pytest
from litellm._logging import verbose_logger
from litellm.llms.vertex_ai.gemini import transformation as gemini_transformation
from litellm.llms.vertex_ai.gemini import vertex_and_google_ai_studio_gemini as gemini_config
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

Route = Literal["gemini", "vertex_ai"]

# raw-llm: the upstream body builder's dictionaries are unparameterized.
_transform_request_body = cast(
    "Callable[..., object]", gemini_transformation._transform_request_body
)


@pytest.fixture
def sampling_log(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Observe LiteLLM even when propagation is off; reset its newer warning cache."""
    # raw-llm: the floor logs every call; newer releases cache this private helper.
    notice = getattr(gemini_config, "_log_gemini_sampling_params_deprecated", None)
    clear = cast("Callable[[], None] | None", getattr(notice, "cache_clear", None))
    if clear is not None:
        clear()
    verbose_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            yield caplog
    finally:
        verbose_logger.removeHandler(caplog.handler)
        if clear is not None:
            clear()


def _body(route: Route, model: str, params: dict[str, object]) -> dict[str, object]:
    config = ProviderConfigManager.get_provider_chat_config(
        model=model, provider=LlmProviders(route)
    )
    assert config is not None, f"No config for {route}/{model}"
    mapped = cast(
        "dict[str, object]",
        config.map_openai_params(  # pyright: ignore[reportUnknownMemberType]
            non_default_params=params, optional_params={}, model=model, drop_params=False
        ),
    )
    return cast(
        "dict[str, object]",
        _transform_request_body(
            messages=[{"role": "user", "content": "hi"}],
            model=model,
            optional_params=mapped,
            custom_llm_provider=route,
            litellm_params={},
            cached_content=None,
        ),
    )


@pytest.mark.parametrize("route", ["gemini", "vertex_ai"])
@pytest.mark.parametrize(
    "model", ["gemini-3-pro-preview", "gemini-3.1-flash-lite", "gemini-4-flash"]
)
def test_omitted_sampling_stays_absent(
    route: Route, model: str, sampling_log: pytest.LogCaptureFixture
) -> None:
    body = _body(route, model, {})
    assert body.get("contents"), body  # Empty/no-op transformations must fail.
    generation = cast("dict[str, object]", body.get("generationConfig") or {})
    assert not {"temperature", "top_p", "top_k", "topP", "topK"}.intersection(generation), body
    assert not any("DeprecationWarning" in record.getMessage() for record in sampling_log.records)


@pytest.mark.parametrize("route", ["gemini", "vertex_ai"])
@pytest.mark.parametrize("temperature", [0.0, 0.4])
def test_explicit_sampling_and_warning_are_observable(
    route: Route,
    temperature: float,
    sampling_log: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm

    model = "gemini-3-pro-preview"
    # Pin the capability, not the mapper: future cost-map changes must not turn
    # this preservation control into a test of unsupported-sampling policy.
    # raw-llm: the dependency model table is unparameterized.
    costs = cast("dict[str, dict[str, object]]", litellm.model_cost)
    for key in (model, f"gemini/{model}", f"vertex_ai/{model}"):
        monkeypatch.setitem(costs, key, {**costs.get(key, {}), "supports_sampling_params": True})
    body = _body(route, model, {"temperature": temperature, "top_p": 0.8, "top_k": 20})
    generation = cast("dict[str, object]", body["generationConfig"])
    assert generation["temperature"] == temperature
    assert generation["top_p"] == 0.8
    assert generation["top_k"] == 20
    assert any("DeprecationWarning" in record.getMessage() for record in sampling_log.records)
