"""Vertex service tiers: the LiteLLM version condition, the refusal reasons, and the wire form.

The per-model table of forwarded and refused values is in
``test_service_tier_translation.py``. Here: below LiteLLM 1.112.0, the first
release that sends ``"priority"`` and ``"flex"`` to Vertex as the
``X-Vertex-AI-LLM-Shared-Request-Type`` header, every value is refused with a
reason naming the release to upgrade to; a model outside LiteLLM's Gemini
transform is refused for that reason first; and, from 1.112.0, the request
LiteLLM builds through llmkit's own call functions carries the header for
``"priority"`` and ``"flex"`` and no tier at all for ``"default"``. The wire
test patches the HTTP send and the token mint, so nothing reaches the network.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib.metadata import version
from typing import NoReturn, cast

import pytest
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from packaging.version import Version

from llmkit import (
    NO_RETRY,
    Provider,
    ServiceTierUnsupportedError,
    text_llm_call,
    text_llm_call_stream,
)
from llmkit.providers import VertexProvider, make_provider
from llmkit.providers import vertex as vertex_module

_GEMINI = "gemini-3.1-flash-lite"
_HEADER = "X-Vertex-AI-LLM-Shared-Request-Type"
_SENDS_HEADER = Version(version("litellm")) >= Version("1.112.0")


def _vertex() -> VertexProvider:
    provider = make_provider(Provider.VERTEX, vertex_project="p", vertex_location="global")
    assert isinstance(provider, VertexProvider)
    return provider


def _installed_litellm(monkeypatch: pytest.MonkeyPatch, installed: str) -> None:
    """Make the provider read *installed* as LiteLLM's version, whatever is installed."""

    def _version(distribution: str) -> str:
        assert distribution == "litellm"
        return installed

    monkeypatch.setattr(vertex_module, "version", _version)


@pytest.mark.parametrize(
    "installed",
    ["1.108.0", "1.111.1", "1.111.99", "0.200.0", "1.112.0rc1", "1.112.0.dev0", "2.0", "unknown"],
)
@pytest.mark.parametrize("tier", ["priority", "flex", "default"])
def test_every_tier_is_refused_below_the_first_header_release(
    monkeypatch: pytest.MonkeyPatch, installed: str, tier: str
) -> None:
    """An older, pre-release or unrecognised LiteLLM version refuses, naming 1.112.0."""
    _installed_litellm(monkeypatch, installed)
    provider = _vertex()
    with pytest.raises(ServiceTierUnsupportedError) as caught:
        _ = provider.service_tier_kwargs(tier, _GEMINI)
    message = str(caught.value)
    assert "upgrade LiteLLM to 1.112.0 or later" in message
    assert repr(tier) in message
    assert repr(_GEMINI) in message


@pytest.mark.parametrize(
    "installed", ["1.112.0", "1.112.2", "1.113.5", "1.113.5.post1", "1.200.0", "2.0.0"]
)
@pytest.mark.parametrize("tier", ["priority", "flex", "default", "Priority", "FLEX", "Default"])
def test_the_tier_is_forwarded_from_the_first_header_release(
    monkeypatch: pytest.MonkeyPatch, installed: str, tier: str
) -> None:
    """Compared lower-cased, returned as written: LiteLLM lower-cases it for the header."""
    _installed_litellm(monkeypatch, installed)
    assert _vertex().service_tier_kwargs(tier, _GEMINI) == {"service_tier": tier}


@pytest.mark.parametrize("installed", ["1.108.0", "1.113.5"])
@pytest.mark.parametrize("model", ["claude-sonnet-4-6", "gemma-3-27b-it", "gemini/1234567890"])
def test_a_model_outside_the_gemini_transform_is_refused_whatever_the_version(
    monkeypatch: pytest.MonkeyPatch, installed: str, model: str
) -> None:
    """The route check comes first, so an upgrade is never suggested where it would not help."""
    _installed_litellm(monkeypatch, installed)
    with pytest.raises(ServiceTierUnsupportedError) as caught:
        _ = _vertex().service_tier_kwargs("priority", model)
    message = str(caught.value)
    assert "only for Gemini models" in message
    assert "upgrade" not in message


@pytest.mark.parametrize("tier", ["auto", "standard", "standard_only", "unspecified"])
def test_a_value_litellm_would_drop_or_send_without_a_tier_is_refused(
    monkeypatch: pytest.MonkeyPatch, tier: str
) -> None:
    _installed_litellm(monkeypatch, "1.113.5")
    with pytest.raises(ServiceTierUnsupportedError, match='takes only "priority", "flex"'):
        _ = _vertex().service_tier_kwargs(tier, _GEMINI)


# --- The wire form, through llmkit's call functions ----------------------------


class _Sent(Exception):
    """Raised by the patched HTTP send once the request is captured."""


def _raised_by_the_send(error: BaseException) -> bool:
    """Whether *error* is, or was caused by, the patched send's :class:`_Sent`."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, _Sent):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


async def _token(*_args: object, **_kwargs: object) -> tuple[str, str]:
    return "token", "p"


def _capture(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, str], str]]:
    """Patch the token mint and the HTTP send; return the captured (url, headers, body)."""
    sent: list[tuple[str, dict[str, str], str]] = []

    async def _post(_self: object, url: str, *_args: object, **kwargs: object) -> NoReturn:
        headers = kwargs.get("headers")
        assert isinstance(headers, Mapping)
        # raw-llm: LiteLLM passes its header dict unparameterized.
        pairs = cast("Mapping[object, object]", headers).items()
        body = kwargs.get("data", kwargs.get("json"))
        sent.append((url, {str(k): str(v) for k, v in pairs}, str(body)))
        raise _Sent

    monkeypatch.setattr(VertexBase, "_ensure_access_token_async", _token)
    monkeypatch.setattr(AsyncHTTPHandler, "post", _post)
    return sent


async def _send(tier: str, *, stream: bool) -> None:
    provider = _vertex()
    if stream:
        async for _ in text_llm_call_stream(
            "hi", feature="vertex-tier-wire", provider=provider, service_tier=tier, retry=NO_RETRY
        ):
            pass
    else:
        _ = await text_llm_call(
            "hi", feature="vertex-tier-wire", provider=provider, service_tier=tier, retry=NO_RETRY
        )


@pytest.mark.skipif(not _SENDS_HEADER, reason="LiteLLM < 1.112.0 sends no Vertex tier header")
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "stream"])
@pytest.mark.parametrize(
    ("tier", "header"),
    [
        ("priority", "priority"),
        ("flex", "flex"),
        ("Priority", "priority"),
        ("default", None),
    ],
)
async def test_litellm_sends_the_tier_as_the_shared_request_header(
    monkeypatch: pytest.MonkeyPatch, tier: str, header: str | None, stream: bool
) -> None:
    """``"priority"`` and ``"flex"`` go out as the header; ``"default"`` goes out with no tier.

    No request carries a tier field in its body. The captured URL is the
    positive control that a request was built at all.
    """
    sent = _capture(monkeypatch)
    # LiteLLM wraps the send's error in its own exception type.
    with pytest.raises(Exception) as caught:
        await _send(tier, stream=stream)
    assert _raised_by_the_send(caught.value), caught.value
    [(url, headers, body)] = sent
    action = "streamGenerateContent" if stream else "generateContent"
    assert f"/models/{_GEMINI}:{action}" in url, url
    sent_header = {k.lower(): v for k, v in headers.items()}.get(_HEADER.lower())
    assert sent_header == header
    assert "serviceTier" not in body
    assert "service_tier" not in body
