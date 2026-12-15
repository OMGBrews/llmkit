"""Live, end-to-end smoke tests against every supported provider.

Unlike the mocked unit tests, these make a *real* structured call through
each provider family and assert the library gets a validated Pydantic
instance back — the one thing mocks can never prove: that our model
strings, ``instructor.Mode`` pinning, and credential kwargs are actually
accepted by the provider's API.

Two kinds of test live here, and the difference is the model id:

* ``test_live_default_model`` is parametrized over the whole :class:`Provider`
  enum and passes **no** ``model=``, so each provider resolves its own
  ``_default_model``. This is the gate that a default the vendor has retired
  cannot ship (it is the one OpenRouter's dead ``google/gemini-2.0-flash-001``
  slipped through for several releases). Its model ids are deliberately *not*
  env-overridable.
* The per-provider ``test_<name>_live`` tests drive an explicit, env-overridable
  ``*_SMOKE_MODEL``. They pin wire-level behaviour (OpenRouter's strict ``json_schema``
  enforcement, ``Mode.JSON_SCHEMA`` on Gemini Enterprise Agent Platform (formerly Vertex AI)) and
  give a maintainer whose key lacks access to a default a way to still exercise the provider.

**These are the live half of an explicit split.** Every test in this module is
marked ``@pytest.mark.live`` (via ``pytestmark`` below) and runs *only* when
``--run-live`` is passed. The ``conftest.py`` switch — never the presence of a
key — decides whether they run, so the same command behaves identically on every
machine. Plain ``pytest`` (CI, contributors, no keys) never collects a live
call; offline tests, conversely, never touch the network or read a credential.
There is no in-between and no test that quietly changes mode with the
environment.

Under ``--run-live`` every test here **must pass**: a missing key or an
unreachable Ollama server is a hard **failure**, not a skip — you asked for live
coverage, so a provider can't be silently dropped. Export every credential and
start a local Ollama server first (this is the release gate; see
``docs/operations`` in the maintainer workspace):

    OPENROUTER_API_KEY=sk-or-...  \
    GEMINI_API_KEY=...            \
    ANTHROPIC_API_KEY=...         \
    OPENAI_API_KEY=sk-...         \
    DEEPSEEK_API_KEY=sk-...       \
    CEREBRAS_API_KEY=csk-...      \
    MOONSHOT_API_KEY=sk-...       \
    QWENCLOUD_API_KEY=sk-...      \
    uv run pytest tests/integration --run-live -v

To exercise a single provider you have a key for, select it explicitly rather
than relying on which keys happen to be set, e.g.
``uv run pytest tests/integration --run-live -k openai``.

Provider -> credential it reads:

    OpenRouter  OPENROUTER_API_KEY          https://openrouter.ai/keys
    Google      GEMINI_API_KEY              https://aistudio.google.com/apikey
    Anthropic   ANTHROPIC_API_KEY           https://console.anthropic.com/settings/keys
    OpenAI      OPENAI_API_KEY              https://platform.openai.com/api-keys
    DeepSeek    DEEPSEEK_API_KEY            https://platform.deepseek.com/api_keys
    Cerebras    CEREBRAS_API_KEY            https://cloud.cerebras.ai
    Moonshot    MOONSHOT_API_KEY            https://platform.kimi.ai
    Alibaba     QWENCLOUD_API_KEY           https://www.qwencloud.com  (Singapore key by
                                            default; QWENCLOUD_API_BASE for another region)
    Ollama      (local server on :11434)    https://ollama.com  (no key)
    Bedrock     AWS chain + AWS_REGION_NAME https://console.aws.amazon.com  (see below)
    Google's Agent Platform
                Google ADC + VERTEXAI_*     https://console.cloud.google.com (see below)

Ollama reads no key — it needs a reachable server instead. Point ``OLLAMA_HOST``
at it (default ``http://localhost:11434``); in the maintainer devcontainer
Ollama runs on the host, reached at ``http://host.docker.internal:11434``.

Bedrock is the one deliberate exception to "every live test must pass under
``--run-live``". It needs both an AWS account *and* the optional ``boto3``
dependency, which ships only with the ``omg-llmkit[bedrock]`` extra. Its test
is therefore gated with ``pytest.importorskip("boto3")`` — a *structural*
skip (the dependency isn't installed), not the env-driven mode switch this
module otherwise forbids. ``uv sync`` installs boto3 (the ``dev`` dependency
group pulls the ``[bedrock]`` extra); export ``AWS_REGION_NAME`` plus ambient
AWS credentials to run
it; once boto3 is present, a missing region/credential is a hard failure like
every other provider, not a skip. Secrets come from the AWS chain — they are
never passed through ``LLMClientConfig``.

Google's Agent Platform is the same kind of structural exception. It needs both a GCP project *and*
the optional ``google-auth`` dependency (``omg-llmkit[vertex]``), so its test is gated with
``pytest.importorskip("google.auth")``. Install the extra (``uv sync`` already pulls it) and export
``VERTEXAI_PROJECT`` / ``VERTEXAI_LOCATION`` plus resolvable Application Default Credentials
(``gcloud auth application-default login``) to run it; once google-auth is present, a missing
project/location/credential is a hard failure like every other provider, not a skip. Credentials
come from the ADC chain — they are never passed through ``LLMClientConfig``; ``vertex_location``
selects the data-residency region. This is also where the ``Mode.JSON_SCHEMA`` pin for Gemini on
Google's Agent Platform is *measured*, not trusted.
"""

from __future__ import annotations

import contextlib
import copy
import enum
import os
import socket
import time
from collections.abc import Awaitable, Callable, Generator
from typing import NoReturn, Protocol, TypedDict, assert_never, cast, override
from unittest.mock import patch

import instructor
import litellm
import pytest
from litellm.exceptions import BadRequestError
from pydantic import BaseModel, field_validator

from llmkit import (
    NO_RETRY,
    ChatMessage,
    ChoiceAnswer,
    ChoiceQuestion,
    LLMProviderInterface,
    PredicateAnswer,
    PredicateQuestion,
    Provider,
    ScoreAnswer,
    ScoreQuestion,
    TextDeltaEvent,
    ToolCallResult,
    ToolDefinition,
    ToolName,
    capture_llm_records,
    decision_llm_call,
    model_from_json_schema,
    structured_llm_call,
    text_llm_call,
    text_llm_call_stream,
    tool_llm_call,
    tool_llm_call_stream,
    tool_result_message,
)
from llmkit.providers import LLMClientConfig, OpenRouterProvider, make_provider

# Every test in this module makes a real API call. The marker is what the
# ``--run-live`` switch in conftest.py keys off of: without the flag these are
# skipped at collection (deterministically, regardless of any credentials in the
# environment); with it, they all run and must pass.
pytestmark = pytest.mark.live


class _Boto3Session(Protocol):
    """The slice of ``boto3.Session`` the Bedrock credential probe touches."""

    def get_credentials(self) -> object | None: ...


class _Boto3Module(Protocol):
    """Typed view of the dynamically-imported ``boto3`` module.

    ``pytest.importorskip`` returns ``Any``; narrowing it to this Protocol keeps
    the credential check below precisely typed instead of leaking ``reportAny``.
    """

    def Session(self) -> _Boto3Session: ...


class _GoogleAuthModule(Protocol):
    """Typed view of the dynamically-imported ``google.auth`` module.

    ``google.auth.default()`` resolves the ambient Application Default
    Credentials, returning ``(credentials, project_id)`` or raising when none
    resolve. Narrowing the ``importorskip`` result to this Protocol keeps the
    credential probe precisely typed instead of leaking ``reportAny``.
    """

    def default(self) -> tuple[object, object]: ...


class CountryProfile(BaseModel):
    """Multi-field, multi-type smoke schema: cheap to generate, strict to verify.

    Deliberately exercises a string, an integer, a boolean, and a list so a
    structured-output mode that silently drops or empties fields (the
    ``Mode.TOOLS_STRICT`` regression on ``gpt-4.1-mini`` that returned empty
    fields yet flaked green) cannot satisfy the assertion by luck — every
    field is checked below. The values are *dictated by the prompt* (an
    extraction, not a knowledge recall), so the correct answer is fully
    deterministic and within reach of every supported model regardless of how
    much geography it knows.
    """

    country: str
    capital: str
    continent: str
    eu_member: bool
    land_borders: int
    largest_cities: list[str]


class _AdditionArgs(BaseModel):
    """Arguments for the deliberately tiny, deterministic live tool."""

    left: int
    right: int


class _LookupArgs(BaseModel):
    """Arguments for the deliberately non-derivable live tool."""

    key: str


class _ToolAnswer(BaseModel):
    total: int


class _TemperatureUnit(enum.StrEnum):
    """A string enum: the one enum shape Gemini's ``Schema`` subset accepts."""

    CELSIUS = "celsius"
    FAHRENHEIT = "fahrenheit"


class _ForecastLocation(BaseModel):
    city: str
    country: str


class _ForecastArgs(BaseModel):
    """A nested model plus a string enum — the shape that carries ``$defs``.

    ``model_json_schema()`` renders ``where`` and ``unit`` as ``$ref``s into a
    ``$defs`` block, and llmkit forwards ``parameters`` verbatim, so this is the
    schema whose survival to the wire the Gemini guarantee is about.
    """

    where: _ForecastLocation
    unit: _TemperatureUnit
    days: int


# Cheap, broadly-available default models per provider. Override via the
# matching ``*_SMOKE_MODEL`` env var if a key lacks access to one of these.
# OpenRouter is deliberately covered TWICE — see the two tests below. This
# constant is the *override* half: an open model hosted by many OpenRouter
# providers (so it won't 404 when a single vendor slug is retired) and the one
# measured to stochastically echo the schema under a non-strict json_schema, so
# it doubles as the canary for the provider's strict-enforcement upgrade. The
# provider's own default model is covered separately, and on purpose is NOT
# overridable from the environment.
_OPENROUTER_MODEL = os.getenv("OPENROUTER_SMOKE_MODEL", "mistralai/mistral-nemo")
_GOOGLE_MODEL = os.getenv("GOOGLE_SMOKE_MODEL", "gemini-3.1-flash-lite")
_ANTHROPIC_MODEL = os.getenv("ANTHROPIC_SMOKE_MODEL", "claude-haiku-4-5-20251001")
_OPENAI_MODEL = os.getenv("OPENAI_SMOKE_MODEL", "gpt-4.1-mini")
_DEEPSEEK_MODEL = os.getenv("DEEPSEEK_SMOKE_MODEL", "deepseek-chat")
# The second of Cerebras's two shared-inference models; the default
# (gpt-oss-120b) is covered by ``test_live_default_model``.
_CEREBRAS_MODEL = os.getenv("CEREBRAS_SMOKE_MODEL", "qwen-3.8-27b")
# Older, cheaper siblings of the Moonshot and Alibaba defaults (kimi-k3.1-pro and
# qwen3.7-plus, covered by ``test_live_default_model``). Both reason by default.
_MOONSHOT_MODEL = os.getenv("MOONSHOT_SMOKE_MODEL", "kimi-k2.6")
_ALIBABA_MODEL = os.getenv("ALIBABA_SMOKE_MODEL", "qwen-flash")
# The provider's default: Claude Haiku 4.5 via its cross-region inference
# profile. Override with another profile- or partition-prefixed id (e.g.
# ``eu.anthropic.claude-...``) when the account routes elsewhere.
_BEDROCK_MODEL = os.getenv("BEDROCK_SMOKE_MODEL", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
# Gemini on Google's Agent Platform: same model family as the AI Studio smoke model. Override with
# another Gemini id available on Google's Agent Platform if the project lacks access.
_VERTEX_MODEL = os.getenv("VERTEX_SMOKE_MODEL", "gemini-3.1-flash-lite")
_OLLAMA_MODEL = os.getenv("OLLAMA_SMOKE_MODEL", "llama3.2")
# Where the Ollama server lives. Default is an in-process localhost server; in
# the maintainer devcontainer Ollama runs on the *host*, so the container sets
# OLLAMA_HOST=http://host.docker.internal:11434. Both the up-check and the
# provider read this same value, so the guard and the real call can't disagree.
# This configures *where* the one server is — it never changes whether the test
# runs (that's --run-live's job).
_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")


def _missing(dep: str) -> NoReturn:
    """Fail a live test whose credential or server is unavailable.

    Only reachable under ``--run-live`` (otherwise the whole module is skipped at
    collection), so a missing dependency is an *error*, not a skip: opting into
    live coverage and then silently dropping a provider is exactly the
    looks-green-but-untested trap this split exists to prevent. Returns
    ``NoReturn`` so callers get type-narrowing on a just-checked key.
    """
    pytest.fail(f"{dep} — required when --run-live is set")


async def _assert_structured_roundtrip(
    provider: LLMProviderInterface, reasoning_effort: str | None = None
) -> None:
    """Drive one real structured call and check the parsed result.

    ``reasoning_effort`` is opt-in per provider: only some provider/model
    pairs accept it (Gemini's 2.5 thinking models do; e.g. Mistral's models
    do not, and litellm raises rather than drop it). Default ``None`` sends
    nothing, so the call works everywhere.

    ``max_tokens`` is capped: OpenRouter checks *affordability* against the
    requested budget, and with no cap that budget defaults to the model's
    full context window — so a low account balance rejects the call with a
    402 that names credits, not the real coupling (observed 2026-07-14:
    "You requested up to 65536 tokens, but can only afford 12176"). The cap
    makes the gate's verdict depend on the pins, not the balance. 1024 is
    ~15x what the smoke schema needs, so it can't cause the truncation
    fail-fast (``OutputLimitError``) on a healthy provider.

    Every field of :class:`CountryProfile` is asserted: a half-working mode
    that empties or drops any field fails *deterministically* here rather
    than flaking green on the one easy field.
    """
    result = await structured_llm_call(
        # An extraction with the answer fully specified, so the result is
        # deterministic and a dropped/empty field is unambiguously wrong.
        "Extract the following facts about France into the schema. "
        + "Country: France. Capital: Paris. Continent: Europe. "
        + "Member of the European Union: yes. Number of bordering countries: 8. "
        + "Three largest cities by population: Paris, Marseille, Lyon.",
        CountryProfile,
        feature="integration-smoke",
        label=provider.name,
        provider=provider,
        reasoning_effort=reasoning_effort,
        max_tokens=1024,
    )
    assert isinstance(result, CountryProfile)
    assert result.country.strip().lower() == "france"
    assert result.capital.strip().lower() == "paris"
    assert result.continent.strip().lower() == "europe"
    assert result.eu_member is True
    assert result.land_borders == 8
    assert {city.strip().lower() for city in result.largest_cities} == {
        "paris",
        "marseille",
        "lyon",
    }


def _ollama_up() -> bool:
    """True if an Ollama server answers at ``OLLAMA_HOST`` (default localhost)."""
    netloc = _OLLAMA_HOST.split("://", 1)[-1]
    name, _, port = netloc.partition(":")
    try:
        with socket.create_connection((name or "localhost", int(port or 11434)), timeout=2):
            return True
    except OSError:
        return False


class _LiveCredentials(TypedDict, total=False):
    """The credential kwargs a live provider needs, as accepted by ``make_provider``.

    Deliberately excludes ``model``: these are the *credentials only*, so the
    same resolved value can build either a default-model provider or an
    override-model one without a caller being able to smuggle a model in.
    """

    api_key: str
    base_url: str
    aws_region_name: str
    vertex_project: str
    vertex_location: str


def _require_env(*names: str) -> str:
    """First non-empty value among ``names``; fail the live test if none is set."""
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    _missing(f"{' / '.join(names)} not set")


def _live_credentials(provider: Provider) -> _LiveCredentials:
    """Resolve one provider's real credentials, failing loudly when any is absent.

    The **single** place the live suite probes for a credential — both the
    default-model gate and the override-model tests below build from this, so
    the two can never disagree about what a provider needs.

    The ``match`` has no catch-all and ends in :func:`typing.assert_never`, which
    is what makes the default-model coverage *structural* rather than a list
    someone must remember to extend: a newly-added :class:`Provider` member with
    no ``case`` here is a basedpyright error, and an unwired one raises rather
    than silently resolving to nothing.
    """
    match provider:
        case Provider.OPENROUTER:
            return {"api_key": _require_env("OPENROUTER_API_KEY")}
        case Provider.OLLAMA:
            if not _ollama_up():
                _missing(f"no Ollama server at {_OLLAMA_HOST} (run `ollama serve`)")
            return {"base_url": _OLLAMA_HOST}
        case Provider.GOOGLE:
            return {"api_key": _require_env("GEMINI_API_KEY", "GOOGLE_API_KEY")}
        case Provider.ANTHROPIC:
            return {"api_key": _require_env("ANTHROPIC_API_KEY")}
        case Provider.OPENAI:
            return {"api_key": _require_env("OPENAI_API_KEY")}
        case Provider.DEEPSEEK:
            return {"api_key": _require_env("DEEPSEEK_API_KEY")}
        case Provider.CEREBRAS:
            return {"api_key": _require_env("CEREBRAS_API_KEY")}
        case Provider.MOONSHOT:
            return {"api_key": _require_env("MOONSHOT_API_KEY")}
        case Provider.ALIBABA:
            # The default endpoint is QwenCloud's Singapore region and keys are
            # regional, so QWENCLOUD_API_BASE (read by the provider itself) is
            # how an account in another region runs this suite.
            return {"api_key": _require_env("QWENCLOUD_API_KEY")}
        case Provider.BEDROCK:
            # boto3 ships only with the optional `omg-llmkit[bedrock]` extra.
            # Skipping when it's absent is a *structural* gate (the dependency
            # isn't installed), not the env-driven mode switch this module
            # forbids — Bedrock uniquely needs both that extra and an AWS
            # account, which plain `--run-live` cannot assume. Once the extra IS
            # installed the usual hard-fail rule applies: a missing region or
            # credential fails the test rather than skipping it.
            boto3 = cast(
                "_Boto3Module",
                pytest.importorskip("boto3", reason="install omg-llmkit[bedrock] for live Bedrock"),
            )
            region = _require_env("AWS_REGION_NAME", "AWS_REGION")
            if boto3.Session().get_credentials() is None:
                _missing("no resolvable AWS credentials in the chain (env / profile / role)")
            # Secrets resolve from the ambient AWS chain; only the region is explicit.
            return {"aws_region_name": region}
        case Provider.VERTEX:
            # Same structural gate as Bedrock: google-auth ships only with the optional
            # `omg-llmkit[vertex]` extra, and Google's Agent Platform also needs a GCP project that
            # `--run-live` cannot assume.
            google_auth = cast(
                "_GoogleAuthModule",
                pytest.importorskip(
                    "google.auth",
                    reason="install omg-llmkit[vertex] for live calls to Google's Agent Platform",
                ),
            )
            project = _require_env("VERTEXAI_PROJECT", "GOOGLE_CLOUD_PROJECT")
            location = os.getenv("VERTEXAI_LOCATION")
            if not location:
                _missing("VERTEXAI_LOCATION not set (it selects the data-residency region)")
            try:
                # Only the no-raise matters: this resolves the ambient ADC or errors.
                _ = google_auth.default()
            except Exception:  # google.auth.exceptions.DefaultCredentialsError and friends
                _missing("no resolvable Google ADC (run `gcloud auth application-default login`)")
            # Credentials resolve from the ambient ADC chain; only project + the
            # residency location are explicit.
            return {"vertex_project": project, "vertex_location": location}
    assert_never(provider)


# Gemini (AI Studio *and* Google's Agent Platform) thinks by default, and the Gemini 3.1
# defaults cannot turn it off, so "disable" raises there: send the portable "lowest" so the
# smoke call doesn't burn reasoning tokens on a trivial extraction. Claude routes exercise
# the portable disable translation, honoured on their defaults, as do Moonshot and Alibaba, whose
# vendors would otherwise silently keep thinking on (Moonshot) or reject the value (Alibaba)
# without the translation to "none". Other providers send nothing because some models reject
# the knob outright.
_REASONING_EFFORT: dict[Provider, str] = {
    Provider.ANTHROPIC: "disable",
    Provider.BEDROCK: "disable",
    Provider.MOONSHOT: "disable",
    Provider.ALIBABA: "disable",
    Provider.GOOGLE: "lowest",
    Provider.VERTEX: "lowest",
}


async def _override_roundtrip(provider: Provider, model: str) -> None:
    """Drive one real structured call on an explicitly-named (``*_SMOKE_MODEL``) model.

    The override half of the split: this is what a maintainer whose key lacks
    access to a provider's default can repoint, and what pins the *wire shape*
    (see ``test_openrouter_live``). The model id it drives is deliberately
    env-overridable — which is exactly why it can never stand in for
    :func:`test_live_default_model`, whose model id must not be.
    """
    built = make_provider(provider, model=model, **_live_credentials(provider))
    await _assert_structured_roundtrip(built, reasoning_effort=_REASONING_EFFORT.get(provider))


async def _assert_tool_roundtrip(provider: LLMProviderInterface) -> None:
    """Offer a tool, return its result, then require a natural-language finish.

    The tool is a *lookup*, not arithmetic, so the result is one the model
    cannot derive on its own: a model that can compute ``2 + 3`` in its head
    would answer "5" even if the tool result never reached it, which would let
    a dropped ``tool_result_message`` pass unnoticed. The second turn re-sends
    the history with ``tool_choice="none"`` plus an explicit request for the
    result — Gemini's flash-lite models treat a completed tool exchange with no
    instruction as a finished conversation and may reply with an empty
    completion (``text=None``, ``stop_reason='stop'``, zero completion tokens).
    The instruction names no expected value, so the answer still has to come
    from the tool result.
    """
    lookup = ToolDefinition.from_model("lookup", _LookupArgs, "Look up a stored value by its key.")
    history: list[ChatMessage] = [
        {
            "role": "user",
            "content": "Use the lookup tool to fetch the stored value for key 'answer'.",
        }
    ]
    requested = await tool_llm_call(
        history,
        [lookup],
        feature="integration-tool-smoke",
        label=provider.name,
        provider=provider,
        tool_choice=ToolName("lookup"),
        max_tokens=256,
    )
    assert len(requested.tool_calls) == 1
    call = requested.tool_calls[0]
    assert call.name == "lookup"
    assert call.validated == _LookupArgs(key="answer")
    history.extend([requested.to_message(), tool_result_message(call.id, "6560")])
    history.append({"role": "user", "content": "State the result in one short sentence."})
    finished = await tool_llm_call(
        history,
        [lookup],
        feature="integration-tool-smoke",
        label=provider.name,
        provider=provider,
        tool_choice="none",
        max_tokens=256,
    )
    assert finished.tool_calls == []
    assert finished.text is not None
    assert "6560" in finished.text


async def _assert_unnormalised_schema_roundtrip(provider: LLMProviderInterface) -> None:
    """Two schemas llmkit does *not* pre-process still reach the provider intact.

    The tool lane forwards ``ToolDefinition.parameters`` verbatim, so a
    ``from_model()`` schema arrives at the transport carrying ``$defs``,
    ``$ref`` and ``additionalProperties`` — none of which Gemini's ``Schema``
    subset accepts. ``tests/providers/test_gemini_tool_schema_transport.py``
    pins that LiteLLM normalises them; this asserts the *provider* accepts the
    result, which is the half no offline test can prove. Both tools are offered
    in one request, so the no-argument declaration and the nested-model one are
    measured on the same wire payload.

    A regression here is a 400 from the provider, not a wrong answer — the
    assertions are deliberately about the call being made, not about forecasting.
    """
    forecast = ToolDefinition.from_model(
        "forecast", _ForecastArgs, "Look up a weather forecast for a city."
    )
    # The portable no-argument schema, documented in the README: an empty
    # ``properties`` map, which the transport reduces to a bare OBJECT.
    clock = ToolDefinition(
        "current_time", "Get the current time.", {"type": "object", "properties": {}}
    )

    requested = await tool_llm_call(
        [
            {
                "role": "user",
                "content": ("Use the forecast tool for Ottawa, Canada, in celsius, for 3 days."),
            }
        ],
        [forecast, clock],
        feature="integration-tool-schema-smoke",
        label=provider.name,
        provider=provider,
        tool_choice=ToolName("forecast"),
        max_tokens=256,
    )

    assert len(requested.tool_calls) == 1
    call = requested.tool_calls[0]
    assert call.name == "forecast"
    # The nested model and the enum survived the transform semantically: the
    # provider filled both, and llmkit validated the result against the model.
    assert isinstance(call.validated, _ForecastArgs)
    assert call.validated.where.city.lower() == "ottawa"
    assert call.validated.unit is _TemperatureUnit.CELSIUS

    # The no-arg tool travelled in the same payload; ask for it explicitly to
    # prove its bare OBJECT declaration is callable, not merely accepted.
    history: list[ChatMessage] = [{"role": "user", "content": "What time is it right now?"}]
    timed = await tool_llm_call(
        history,
        [forecast, clock],
        feature="integration-tool-schema-smoke",
        label=provider.name,
        provider=provider,
        tool_choice=ToolName("current_time"),
        max_tokens=256,
    )
    assert [requested_call.name for requested_call in timed.tool_calls] == ["current_time"]
    assert timed.tool_calls[0].arguments == {}


async def _assert_compose_roundtrip(provider: LLMProviderInterface) -> None:
    """One request can ask for a tool or return a validated final answer."""
    add = ToolDefinition.from_model("add", _AdditionArgs, "Add two integer values.")
    result = await tool_llm_call(
        "Return the final answer 5 as JSON. Do not call a tool.",
        [add],
        feature="integration-compose-smoke",
        label=provider.name,
        provider=provider,
        tool_choice="none",
        output_schema=_ToolAnswer,
        max_tokens=128,
    )
    assert result.tool_calls == []
    assert result.parsed == _ToolAnswer(total=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [Provider.ANTHROPIC, Provider.OPENAI])
async def test_live_compose_tools_with_structured_final(provider: Provider) -> None:
    """The two measured compose routes produce a validated final answer."""
    built = make_provider(provider, **_live_credentials(provider))
    await _assert_compose_roundtrip(built)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", list(Provider))
async def test_live_default_model(provider: Provider) -> None:
    """Every provider's own ``_default_model`` survives a real structured call.

    This test exists because ``OpenRouterProvider._default_model`` was
    ``google/gemini-2.0-flash-001`` for several releases *after* OpenRouter
    retired it: the slug left the catalog, so every call that took the default
    died with ``NotFoundError: No endpoints found``, and no consumer could
    construct the provider without naming a model. The live suite never caught
    it because every OpenRouter test passed an explicit ``model=``.

    Passing **no model** is therefore the entire point — each provider must
    resolve its own default, so a default the vendor has retired fails *this*
    release gate instead of shipping. For the same reason there is deliberately
    no ``*_SMOKE_MODEL`` override honoured here: one that could repoint this call
    at a model the default isn't would restore the exact blind spot it closes.
    The override models live in the per-provider tests below.

    Parametrizing over :class:`Provider` (rather than hand-writing one test per
    provider) is what keeps the coverage structural: a provider added later is
    picked up here the moment its enum member exists, and :func:`_live_credentials`
    will not type-check until someone says how to authenticate it.
    """
    built = make_provider(provider, model=None, **_live_credentials(provider))
    try:
        await _assert_structured_roundtrip(built, reasoning_effort=_REASONING_EFFORT.get(provider))
    except Exception as exc:
        # Vendors name a dead model inconsistently (OpenRouter's was a bare
        # "404 No endpoints found"). Naming it ourselves means a red gate always
        # says *which* id to go replace, whatever the provider chose to say.
        exc.add_note(
            f"This call used {provider.value}'s own _default_model, which resolved "
            + f"to {built.litellm_model()!r}. If the vendor has retired that id, "
            + f"replace {type(built).__name__}._default_model."
        )
        raise


@pytest.mark.asyncio
async def test_openrouter_strict_schema_ref_hygiene_live() -> None:
    """A ``model_from_json_schema`` model with described enum + object fields
    survives OpenAI's strict ``response_format`` validator.

    Regression for the 0.7.0 emission: the enum factored into ``$defs`` with
    the ``description`` beside the ``$ref``, and every OpenAI-served model
    rejected the call with a 400 (``$ref cannot have keywords
    {'description'}``) — reported by found-in-words, whose judge rubrics all
    use exactly this shape via ``openai/gpt-4o-mini`` on OpenRouter. The
    model id is deliberately NOT env-overridable: it must stay an
    OpenAI-served slug, because OpenAI's strict validator (reached through
    OpenRouter's ``strict_json_schema`` upgrade) is the thing under test.
    Non-OpenAI models accept the broken shape, which is what masked the bug.
    """
    schema: dict[str, object] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "recognizability_score": {
                "type": "integer",
                "enum": [-1, 1, 2, 3, 4, 5],
                "description": "How recognizable the phrase is; -1 means not a real phrase.",
            },
            "assessment": {
                "type": "object",
                "description": "Structured detail behind the score.",
                "additionalProperties": False,
                "properties": {
                    "confident": {
                        "type": "boolean",
                        "description": "Whether the judgement is confident.",
                    }
                },
                "required": ["confident"],
            },
        },
        "required": ["recognizability_score", "assessment"],
    }
    judgment = model_from_json_schema(schema, name="phrase_judgment")
    provider = make_provider(
        Provider.OPENROUTER,
        model="openai/gpt-4o-mini",
        **_live_credentials(Provider.OPENROUTER),
    )
    result = await structured_llm_call(
        # Dictate the answer so the assertion is deterministic: a 400 from the
        # schema validator is the failure this test exists to catch, and a
        # correctly-parsed dictated value proves the round trip.
        "Judge the phrase 'the quick brown fox'. It is extremely recognizable: "
        + "score it exactly 5, and mark the assessment as confident.",
        judgment,
        feature="integration-smoke",
        label="openrouter-strict-ref-hygiene",
        provider=provider,
        max_tokens=1024,
    )
    assert result.model_dump() == {
        "recognizability_score": 5,
        "assessment": {"confident": True},
    }


# An OpenAI model on OpenRouter, for the two tests below that pin the request to
# an OpenAI-served endpoint. Overridable like the other smoke models; the pin
# makes a non-OpenAI override fail loudly (no endpoint matches) rather than
# quietly measure another vendor's validator.
_OPENROUTER_OPENAI_MODEL = os.getenv("OPENROUTER_OPENAI_SMOKE_MODEL", "openai/gpt-4o-mini")

#: OpenRouter's provider-routing preferences that restrict a request to OpenAI's
#: own endpoints, with no fallback to another serving provider.
_OPENAI_ONLY_ROUTING: dict[str, object] = {"order": ["openai"], "allow_fallbacks": False}


class _OpenAIServedOpenRouter(OpenRouterProvider):
    """OpenRouter with its routing narrowed to OpenAI-served endpoints.

    The override the provider docstring names for a host that needs different
    routing. It extends, rather than replaces, the shipped ``require_parameters``
    preference, so the request differs from the shipped provider's only in where
    OpenRouter may route it. Pinning matters because an unpinned request can
    land on an endpoint whose validator differs from OpenAI's: when measured on
    2026-11-02, OpenAI- and Azure-served endpoints answered HTTP 400 to a
    ``strict`` schema with an open nested object or a defaulted field, and
    routing to Bedrock masked that 400.
    """

    @override
    def completion_kwargs(self) -> dict[str, object]:
        kwargs = super().completion_kwargs()
        body = cast("dict[str, object]", kwargs["extra_body"])
        routing = cast("dict[str, object]", body["provider"])
        return {
            **kwargs,
            "extra_body": {**body, "provider": {**routing, **_OPENAI_ONLY_ROUTING}},
        }


def _openai_served_openrouter() -> OpenRouterProvider:
    return _OpenAIServedOpenRouter.build(
        LLMClientConfig(
            provider=Provider.OPENROUTER,
            model=_OPENROUTER_OPENAI_MODEL,
            **_live_credentials(Provider.OPENROUTER),
        )
    )


@contextlib.contextmanager
def _spy_on_the_wire() -> Generator[list[dict[str, object]]]:
    """Record every request's kwargs while still sending it to the provider.

    Wraps the real ``litellm.acompletion`` (the patch point the offline suite
    uses); each recorded entry is a deep copy taken at send time, after llmkit's
    wire mutations (the strict upgrade) have run.
    """
    real_acompletion = cast("Callable[..., Awaitable[object]]", litellm.acompletion)
    sent: list[dict[str, object]] = []

    async def _spy(**kwargs: object) -> object:
        sent.append(copy.deepcopy(kwargs))
        return await real_acompletion(**kwargs)

    with patch("llmkit._litellm.litellm.acompletion", _spy):
        yield sent


async def _structured_call_on_the_wire[T: BaseModel](
    prompt: str, schema: type[T], label: str
) -> tuple[T, list[dict[str, object]]]:
    """Run one live structured call and return its result plus every request's kwargs.

    The requests are recorded by :func:`_spy_on_the_wire`, so each one still
    reaches the provider.
    """
    with _spy_on_the_wire() as sent:
        result = await structured_llm_call(
            prompt,
            schema,
            feature="integration-smoke",
            label=label,
            provider=_openai_served_openrouter(),
            max_tokens=1024,
        )
    assert sent, "no request reached litellm.acompletion"
    for kwargs in sent:
        # The pin reached the wire on every request, so the answer came from an
        # OpenAI-served endpoint or the call failed.
        assert kwargs["extra_body"] == {
            "provider": {"require_parameters": True, **_OPENAI_ONLY_ROUTING}
        }, kwargs["extra_body"]
    return result, sent


def _wire_json_schema(kwargs: dict[str, object]) -> dict[str, object]:
    response_format = cast("dict[str, object]", kwargs["response_format"])
    assert response_format["type"] == "json_schema", response_format
    return cast("dict[str, object]", response_format["json_schema"])


class _Residence(BaseModel):
    city: str
    country: str


# A hand-written model as a host would write it: a nested model and a defaulted
# field, with no ``extra="forbid"``, so the nested object is open and
# ``nickname`` is absent from ``required``. OpenAI's strict validator rejects
# both under ``"strict": true``, so llmkit must send this schema non-strict. The
# rationale is a comment, not a docstring, because pydantic sends a model's
# docstring to the provider as the schema's ``description``.
class _IdiomaticPerson(BaseModel):
    name: str
    residence: _Residence
    nickname: str | None = None


@pytest.mark.asyncio
async def test_openrouter_openai_served_idiomatic_model_live() -> None:
    """An idiomatic hand-written model validates on an OpenAI-served OpenRouter endpoint.

    Before the strict upgrade was narrowed, llmkit sent this schema with
    ``"strict": true`` and OpenAI answered HTTP 400. The wire assertions pin the
    narrowing itself: the request carried no ``strict`` and its root was not
    closed by llmkit.
    """
    result, sent = await _structured_call_on_the_wire(
        "Extract the following facts into the schema. Name: Ada Lovelace. "
        + "City: London. Country: United Kingdom. Nickname: Countess.",
        _IdiomaticPerson,
        "openrouter-openai-idiomatic",
    )

    assert type(result) is _IdiomaticPerson
    assert result.name.strip().lower() == "ada lovelace"
    assert type(result.residence) is _Residence
    assert result.residence.city.strip().lower() == "london"
    assert result.residence.country.strip().lower() == "united kingdom"
    assert result.nickname is not None
    assert result.nickname.strip().lower() == "countess"
    for kwargs in sent:
        json_schema = _wire_json_schema(kwargs)
        schema = cast("dict[str, object]", json_schema["schema"])
        # The shape under test really was sent: a defaulted field, a nested model.
        assert "nickname" not in cast("list[object]", schema["required"]), schema
        assert "$defs" in schema, schema
        assert "strict" not in json_schema, json_schema
        assert "additionalProperties" not in schema, schema
        # Nor did llmkit close the nested model's definition.
        defs = cast("dict[str, dict[str, object]]", schema["$defs"])
        assert "additionalProperties" not in defs["_Residence"], defs


@pytest.mark.asyncio
async def test_openrouter_openai_served_closed_schema_keeps_strict_live() -> None:
    """A closed, all-required generated schema is still sent strict, and validates.

    The counterpart to the idiomatic-model test: narrowing the upgrade must not
    drop ``strict`` for the schemas OpenAI's validator accepts, including a
    nested object that is itself closed.
    """
    schema: dict[str, object] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string"},
            "residence": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
                "required": ["city", "country"],
            },
        },
        "required": ["name", "residence"],
    }
    result, sent = await _structured_call_on_the_wire(
        "Extract the following facts into the schema. Name: Ada Lovelace. "
        + "City: London. Country: United Kingdom.",
        model_from_json_schema(schema, name="closed_person"),
        "openrouter-openai-closed",
    )

    dumped = cast("dict[str, dict[str, str] | str]", result.model_dump())
    residence = cast("dict[str, str]", dumped["residence"])
    assert cast("str", dumped["name"]).strip().lower() == "ada lovelace"
    assert residence["city"].strip().lower() == "london"
    assert residence["country"].strip().lower() == "united kingdom"
    for kwargs in sent:
        json_schema = _wire_json_schema(kwargs)
        assert json_schema["strict"] is True, json_schema
        assert cast("dict[str, object]", json_schema["schema"])["additionalProperties"] is False


@pytest.mark.asyncio
async def test_openrouter_live() -> None:
    """OpenRouter on the *override* model — the strict-enforcement canary.

    ``mistralai/mistral-nemo`` is the model measured to stochastically echo the
    schema back (values nested under ``properties``) when the ``json_schema``
    ``response_format`` is sent non-strict, which is what instructor's core
    ``JSON_SCHEMA`` handler does. So this is the test that fails if the
    provider's ``strict_json_schema`` upgrade ever regresses. It is *not*
    redundant with the default-model test below: that one pins the model id,
    this one pins the wire shape.
    """
    await _override_roundtrip(Provider.OPENROUTER, _OPENROUTER_MODEL)


@pytest.mark.asyncio
async def test_openrouter_reasoning_effort_live() -> None:
    """OpenRouter accepts the native controls the portable values translate to on Gemini.

    The ids are deliberately hard-coded: Gemini 3.1 Flash-Lite cannot turn
    thinking off, so it runs ``"lowest"`` (OpenRouter ``minimal``), while Gemini
    2.5 Flash-Lite runs ``"disable"`` (OpenRouter's true ``none``). The offline
    routing tests capture the corresponding outgoing native bodies; this smoke
    proves each reaches the gateway and returns visible structured output under
    the small shared cap.
    """
    for model, effort in (
        ("google/gemini-3.1-flash-lite", "lowest"),
        ("google/gemini-2.5-flash-lite", "disable"),
    ):
        provider = make_provider(
            Provider.OPENROUTER, model=model, **_live_credentials(Provider.OPENROUTER)
        )
        await _assert_structured_roundtrip(provider, reasoning_effort=effort)


@pytest.mark.asyncio
async def test_gemini_2_disable_live() -> None:
    """``"disable"`` is honoured on a Gemini 2.x id.

    The default-model rows send ``"lowest"`` because Gemini 3.1 cannot turn
    thinking off; this pins the path where ``"disable"`` reaches LiteLLM and
    becomes ``thinkingBudget: 0``, measured rather than inferred. Google AI
    Studio only: Vertex shares the same translation and LiteLLM transform
    (pinned offline in ``test_gemini_thinking_level.py``), and its configured
    residency location may serve no Gemini 2.x model (the ``us`` multi-region
    did not, 2026-11-03).
    """
    built = make_provider(
        Provider.GOOGLE, model="gemini-2.5-flash-lite", **_live_credentials(Provider.GOOGLE)
    )
    await _assert_structured_roundtrip(built, reasoning_effort="disable")


@pytest.mark.asyncio
async def test_google_live() -> None:
    await _override_roundtrip(Provider.GOOGLE, _GOOGLE_MODEL)


@pytest.mark.asyncio
async def test_anthropic_live() -> None:
    await _override_roundtrip(Provider.ANTHROPIC, _ANTHROPIC_MODEL)


@pytest.mark.asyncio
async def test_openai_live() -> None:
    await _override_roundtrip(Provider.OPENAI, _OPENAI_MODEL)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gpt-4.1-mini", "gpt-5.1"])
async def test_openai_reasoning_disable_live(model: str) -> None:
    """Both supported disable paths return valid structured output.

    Fixed model ids keep environment overrides from collapsing the omission
    path (gpt-4.1-mini) and the explicit ``none`` path (gpt-5.1) into one case.
    Offline capture tests establish request shape; a successful response here
    does not independently prove the model's internal reasoning behavior.
    """
    provider = make_provider(Provider.OPENAI, model=model, **_live_credentials(Provider.OPENAI))
    await _assert_structured_roundtrip(provider, reasoning_effort="disable")


@pytest.mark.asyncio
async def test_deepseek_live() -> None:
    # Mode.JSON (not JSON_SCHEMA, which DeepSeek's API rejects) validates on
    # both deepseek-chat and deepseek-reasoner; the default smoke model is
    # deepseek-chat. reasoning_effort is omitted here; the disable translation
    # is covered by test_deepseek_reasoning_disable_live.
    await _override_roundtrip(Provider.DEEPSEEK, _DEEPSEEK_MODEL)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["deepseek-chat", "deepseek-reasoner"])
async def test_deepseek_reasoning_disable_live(model: str) -> None:
    """``"disable"`` turns DeepSeek thinking off on both model names.

    LiteLLM's DeepSeek route enables thinking for every effort except
    ``"none"``, so the provider translates ``"disable"`` to ``"none"``. Before
    that translation, ``"disable"`` returned reasoning content on both models
    (measured 2026-11-02). The responses are read at the transport, so this
    checks the reasoning itself, not only that a valid answer came back.
    """
    provider = make_provider(Provider.DEEPSEEK, model=model, **_live_credentials(Provider.DEEPSEEK))
    await _assert_disable_suppresses_reasoning(provider)


async def _assert_disable_suppresses_reasoning(provider: LLMProviderInterface) -> None:
    """A structured call at ``"disable"`` validates and returns no reasoning.

    The responses are read at the transport, so this checks the reasoning
    itself, not only that a valid answer came back.
    """
    real_acompletion = cast("Callable[..., Awaitable[object]]", litellm.acompletion)
    responses: list[object] = []

    async def _keep_response(**kwargs: object) -> object:
        response = await real_acompletion(**kwargs)
        responses.append(response)
        return response

    with patch("llmkit._litellm.litellm.acompletion", _keep_response):
        await _assert_structured_roundtrip(provider, reasoning_effort="disable")
    assert responses, "no request reached litellm.acompletion"
    for response in responses:
        assert isinstance(response, litellm.ModelResponse), response
        choice = response.choices[0]
        assert isinstance(choice, litellm.Choices), choice
        # LiteLLM deletes ``reasoning_content`` from the message when the
        # provider returned none, so read it with a default.
        reasoning: object = getattr(choice.message, "reasoning_content", None)
        assert not reasoning, reasoning
        usage: object = getattr(response, "usage", None)
        details: object = getattr(usage, "completion_tokens_details", None)
        assert not getattr(details, "reasoning_tokens", None), usage


@pytest.mark.asyncio
async def test_cerebras_live() -> None:
    await _override_roundtrip(Provider.CEREBRAS, _CEREBRAS_MODEL)


@pytest.mark.asyncio
async def test_moonshot_live() -> None:
    # No reasoning_effort: the smoke model thinks by default, so this is the
    # thinking-on structured path; the defaults run with "disable".
    built = make_provider(
        Provider.MOONSHOT, model=_MOONSHOT_MODEL, **_live_credentials(Provider.MOONSHOT)
    )
    await _assert_structured_roundtrip(built)


@pytest.mark.asyncio
async def test_alibaba_live() -> None:
    # Thinking-on structured path on the smoke model, as for Moonshot above.
    built = make_provider(
        Provider.ALIBABA, model=_ALIBABA_MODEL, **_live_credentials(Provider.ALIBABA)
    )
    await _assert_structured_roundtrip(built)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [Provider.MOONSHOT, Provider.ALIBABA])
async def test_moonshot_alibaba_reasoning_disable_live(provider: Provider) -> None:
    """``"disable"`` reaches both vendors as ``"none"`` and turns thinking off.

    Measured 2026-11-14 on the defaults: Moonshot accepted ``"disable"``
    forwarded unchanged and kept thinking, and Alibaba rejected it with a 400;
    ``"none"`` turned thinking off on both.
    """
    await _assert_disable_suppresses_reasoning(
        make_provider(provider, **_live_credentials(provider))
    )


@pytest.mark.asyncio
async def test_moonshot_forced_tool_needs_thinking_off_live() -> None:
    """A named ``tool_choice`` works on Moonshot only with thinking off.

    The default model thinks unless told otherwise, and Moonshot answers a
    named tool with thinking on with a 400 (``tool_choice 'specified' is
    incompatible with thinking enabled``, measured 2026-11-14). The provider
    leaves that refusal to the vendor rather than turning thinking off behind
    the caller's back; this pins both halves so a change in either is seen.
    """
    credentials = _live_credentials(Provider.MOONSHOT)
    await _assert_tool_roundtrip(
        make_provider(Provider.MOONSHOT, reasoning_effort="disable", **credentials)
    )
    await _assert_unnormalised_schema_roundtrip(
        make_provider(Provider.MOONSHOT, reasoning_effort="disable", **credentials)
    )
    lookup = ToolDefinition.from_model("lookup", _LookupArgs, "Look up a stored value by its key.")
    with pytest.raises(BadRequestError, match="incompatible with thinking"):
        _ = await tool_llm_call(
            "Use the lookup tool to fetch the stored value for key 'answer'.",
            [lookup],
            feature="integration-tool-smoke",
            provider=make_provider(Provider.MOONSHOT, **credentials),
            tool_choice=ToolName("lookup"),
            max_tokens=256,
            retry=NO_RETRY,
        )


@pytest.mark.asyncio
async def test_moonshot_thinking_on_tool_loop_live() -> None:
    """A thinking-on Moonshot tool loop finishes on the tool's result.

    llmkit's assistant tool-call message carries no ``reasoning_content``, which
    Moonshot requires on such messages from a reasoning model; LiteLLM inserts a
    placeholder. This measures that the second turn is accepted and answers
    from the tool result. The first turn is unforced, because a named
    ``tool_choice`` needs thinking off on this route.
    """
    provider = make_provider(Provider.MOONSHOT, **_live_credentials(Provider.MOONSHOT))
    lookup = ToolDefinition.from_model("lookup", _LookupArgs, "Look up a stored value by its key.")
    history: list[ChatMessage] = [
        {
            "role": "user",
            "content": "Use the lookup tool to fetch the stored value for key 'answer'.",
        }
    ]
    requested = await tool_llm_call(
        history, [lookup], feature="integration-tool-smoke", provider=provider, max_tokens=1024
    )
    assert len(requested.tool_calls) == 1, requested
    call = requested.tool_calls[0]
    assert call.validated == _LookupArgs(key="answer")
    history.extend([requested.to_message(), tool_result_message(call.id, "6560")])
    history.append({"role": "user", "content": "State the result in one short sentence."})
    finished = await tool_llm_call(
        history,
        [lookup],
        feature="integration-tool-smoke",
        provider=provider,
        tool_choice="none",
        max_tokens=1024,
    )
    assert finished.tool_calls == []
    assert finished.text is not None
    assert "6560" in finished.text


@pytest.mark.asyncio
async def test_alibaba_tool_roundtrip_live() -> None:
    # The default model, thinking on: a named tool_choice is accepted.
    provider = make_provider(Provider.ALIBABA, **_live_credentials(Provider.ALIBABA))
    await _assert_tool_roundtrip(provider)
    await _assert_unnormalised_schema_roundtrip(provider)


@pytest.mark.asyncio
async def test_moonshot_tool_stream_roundtrip_live() -> None:
    provider = make_provider(Provider.MOONSHOT, **_live_credentials(Provider.MOONSHOT))
    await _assert_tool_stream_roundtrip(provider)


@pytest.mark.asyncio
async def test_alibaba_tool_stream_roundtrip_live() -> None:
    """Run with thinking off: with it on, the default streamed no prose before its call.

    Measured 2026-11-14 on qwen3.7-plus (twice): with thinking on, an unforced
    streamed tool turn sent no prose deltas before its call, which the shared
    helper's interleaving claim would fail on for reasons unrelated to the
    transport. With thinking off, prose and the call interleaved.
    """
    provider = make_provider(
        Provider.ALIBABA, reasoning_effort="disable", **_live_credentials(Provider.ALIBABA)
    )
    await _assert_tool_stream_roundtrip(provider)


@pytest.mark.asyncio
async def test_ollama_live() -> None:
    await _override_roundtrip(Provider.OLLAMA, _OLLAMA_MODEL)


@pytest.mark.asyncio
async def test_bedrock_live() -> None:
    await _override_roundtrip(Provider.BEDROCK, _BEDROCK_MODEL)


#: Named only in the validator's error message, so a first attempt cannot
#: produce it and a parsed result carrying it can only come from the re-ask.
_REASK_TOKEN = "heliotrope-7193"


class _ReaskProbe(BaseModel):
    """A schema whose first attempt fails validation by construction."""

    code: str

    @field_validator("code")
    @classmethod
    def _must_be_the_token(cls, value: str) -> str:
        if value.strip() != _REASK_TOKEN:
            raise ValueError(f"code must be exactly {_REASK_TOKEN!r}")
        return value.strip()


# The provider's default model takes Bedrock's native ``outputConfig`` path;
# Sonnet 5.5 with thinking on takes LiteLLM's synthetic ``json_tool_call`` path,
# the one a 0.12.0 report saw split across two tool calls and then refused on
# the re-ask. The Sonnet id is hard-coded rather than env-overridable: it is
# the path that case exists to exercise.
_BEDROCK_REASK_ROUTES = [
    pytest.param(_BEDROCK_MODEL, None, id="bedrock-default-native"),
    pytest.param(
        "global.anthropic.claude-sonnet-5-5", "low", id="bedrock-sonnet-5-5-synthetic-tool"
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "effort"), _BEDROCK_REASK_ROUTES)
async def test_bedrock_schema_repair_reask_is_accepted_live(model: str, effort: str | None) -> None:
    """A first-attempt validation failure on Bedrock is re-asked, accepted and parsed.

    The probe schema rejects every value but a token that appears only in the
    validation error, so attempt 1 fails deterministically and the result can
    carry the token only if instructor's re-ask reached Bedrock, was accepted,
    and was answered. One log record with ``attempt == 1`` proves it was the
    in-call re-ask, not a cross-call retry. A two-tool-call first response
    cannot be forced, so this pins the re-ask's validity, not the split.
    """
    built = make_provider(Provider.BEDROCK, model=model, **_live_credentials(Provider.BEDROCK))
    with capture_llm_records() as records:
        result = await structured_llm_call(
            "Return a JSON object whose `code` field is any single lowercase word.",
            _ReaskProbe,
            feature="integration-reask-smoke",
            label=model,
            provider=built,
            reasoning_effort=effort,
            max_tokens=4096,
        )

    assert result.code == _REASK_TOKEN
    [record] = records
    assert record.error is None
    assert record.attempt == 1


@pytest.mark.asyncio
async def test_vertex_live() -> None:
    # This call is what *measures* the Mode.JSON_SCHEMA pin against Google's Agent Platform live.
    await _override_roundtrip(Provider.VERTEX, _VERTEX_MODEL)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "model"),
    [
        pytest.param(Provider.GOOGLE, _GOOGLE_MODEL, id="google"),
        pytest.param(Provider.VERTEX, _VERTEX_MODEL, id="vertex"),
    ],
)
async def test_gemini_json_strategy_live(provider: Provider, model: str) -> None:
    """Both Gemini providers return a validated hand-written model under ``"json"``.

    ``gemini_structured_output="json"`` selects ``Mode.JSON``: JSON output with
    the schema moved into the system prompt and validated client-side, the
    escape from the repetition-loop trap the Gemini provider docstrings record.
    Before this case the strategy had only a generated-model probe on Google
    (``test_schema_backed_constraints_gemini_json_live``) and no live case on
    Google's Agent Platform.
    """
    built = make_provider(
        provider, model=model, gemini_structured_output="json", **_live_credentials(provider)
    )
    assert built.instructor_mode is instructor.Mode.JSON
    with _spy_on_the_wire() as sent:
        await _assert_structured_roundtrip(built, reasoning_effort=_REASONING_EFFORT.get(provider))
    assert sent, "no request reached litellm.acompletion"
    for kwargs in sent:
        # The JSON strategy on the wire: JSON output with no schema attached and
        # no tool forced, so the schema reached the model only through the prompt.
        assert kwargs["response_format"] == {"type": "json_object"}, kwargs["response_format"]
        assert "tools" not in kwargs, kwargs["tools"]
        assert "tool_choice" not in kwargs, kwargs["tool_choice"]


@pytest.mark.asyncio
async def test_anthropic_tool_roundtrip_live() -> None:
    provider = make_provider(
        Provider.ANTHROPIC, model=_ANTHROPIC_MODEL, **_live_credentials(Provider.ANTHROPIC)
    )
    await _assert_tool_roundtrip(provider)


@pytest.mark.asyncio
async def test_vertex_tool_roundtrip_live() -> None:
    provider = make_provider(
        Provider.VERTEX, model=_VERTEX_MODEL, **_live_credentials(Provider.VERTEX)
    )
    await _assert_tool_roundtrip(provider)


@pytest.mark.asyncio
async def test_google_tool_roundtrip_live() -> None:
    provider = make_provider(
        Provider.GOOGLE, model=_GOOGLE_MODEL, **_live_credentials(Provider.GOOGLE)
    )
    await _assert_tool_roundtrip(provider)


@pytest.mark.asyncio
async def test_google_decision_live() -> None:
    """One decision call answers a predicate, a choice and a score question on AI Studio.

    Google AI Studio is the only route a decision call serves. No ``model`` is
    passed, so the call runs on ``DEFAULT_DECISION_MODEL``, and a retired
    default fails here. The assertions are about the shape and accounting of
    the answer, not the model's judgement: every probability is in range, each
    choice option and score level has one entry, input tokens are charged and
    output tokens are not, a cost is recorded, and the attempt's record carries
    the questions a probability is unreadable without.
    """
    provider = make_provider(Provider.GOOGLE, **_live_credentials(Provider.GOOGLE))
    questions = {
        "is_refund_request": PredicateQuestion("Is the customer asking for a refund?"),
        "topic": ChoiceQuestion(
            "Which topic is the message about?", ["billing", "shipping", "account access"]
        ),
        "urgency": ScoreQuestion(
            "How urgent is the customer's request?", ["low", "medium", "high"]
        ),
    }
    started = time.monotonic()
    with capture_llm_records() as records:
        result = await decision_llm_call(
            "I was charged twice for order 4471 this morning. Please refund the duplicate "
            + "charge today; my rent is due tomorrow.",
            questions,
            feature="integration-decision-smoke",
            label=provider.name,
            provider=provider,
        )
    wall_seconds = time.monotonic() - started

    assert list(result.answers) == list(questions)
    predicate = result.answers["is_refund_request"]
    assert isinstance(predicate, PredicateAnswer), predicate
    assert 0.0 <= predicate.probability <= 1.0, predicate
    choice = result.answers["topic"]
    assert isinstance(choice, ChoiceAnswer), choice
    assert [entry.value for entry in choice.probabilities] == [
        "billing",
        "shipping",
        "account access",
    ], choice
    assert all(0.0 <= entry.probability <= 1.0 for entry in choice.probabilities), choice
    score = result.answers["urgency"]
    assert isinstance(score, ScoreAnswer), score
    assert [entry.label for entry in score.probabilities] == ["low", "medium", "high"], score
    assert all(0.0 <= entry.probability <= 1.0 for entry in score.probabilities), score
    for confidence in (choice.confidence, score.confidence):
        assert confidence is None or 0.0 <= confidence <= 1.0, confidence

    usage = result.usage
    assert usage.prompt_tokens is not None and usage.prompt_tokens > 0, usage
    assert usage.completion_tokens in (0, None), usage
    cost = result.approximate_cost
    assert cost is not None and cost > 0, cost

    [record] = records
    assert record.error is None, record.error
    assert record.schema == "decision"
    assert record.approximate_cost == cost
    assert record.questions is not None
    assert [question["name"] for question in record.questions] == list(questions)
    assert [question["type"] for question in record.questions] == [
        "predicate",
        "choice",
        "score",
    ]
    print(
        f"decision {provider.litellm_model(result.model)}: usage={usage}"
        + f" approximate_cost={cost!r} wall={wall_seconds:.2f}s answers={dict(result.answers)}"
    )


@pytest.mark.asyncio
async def test_cerebras_tool_roundtrip_live() -> None:
    # No ``model``: the default (gpt-oss-120b) is the one whose plain tool
    # round-trip the provider docstring records.
    provider = make_provider(Provider.CEREBRAS, **_live_credentials(Provider.CEREBRAS))
    await _assert_tool_roundtrip(provider)


@pytest.mark.asyncio
async def test_vertex_tool_schema_roundtrip_live() -> None:
    """Gemini accepts a ``from_model`` schema and a no-arg tool, unprocessed.

    Google's Agent Platform leg of the guarantee README states: a consumer hands llmkit a Pydantic
    model with a nested model and an enum, or a no-argument tool, and needs no schema
    pre-processing of their own. Measured on the provider family that would reject the raw schema,
    rather than inferred from Anthropic/OpenAI, which accept ``$ref``/``$defs`` natively and so
    prove nothing here.
    """
    provider = make_provider(
        Provider.VERTEX, model=_VERTEX_MODEL, **_live_credentials(Provider.VERTEX)
    )
    await _assert_unnormalised_schema_roundtrip(provider)


async def _assert_tool_stream_roundtrip(provider: LLMProviderInterface) -> None:
    """Measure what only a live provider can settle about the streamed lane.

    Three claims that no mock can establish, because each is a property of the
    provider's own wire behaviour:

    * **text and tool-call deltas interleave cleanly** — prose arrives as
      events and the tool call still assembles from its fragments, rather than
      one starving the other;
    * **argument fragments reassemble into valid JSON** — the cumulative-index
      accumulation is measured against however this provider actually splits
      them (Gemini sends one complete fragment; Anthropic splits);
    * **``stream_options={"include_usage": True}`` is honoured** — the terminal
      result carries real token counts, which is what keeps the log record's
      ``usage`` and the TPM debit meaningful on this lane.

    The prompt asks for prose *and* a tool call so the interleaving has
    something to interleave; ``tool_choice`` is left ``"auto"`` for the same
    reason, since forcing a call suppresses the prose on both families.
    """
    add = ToolDefinition.from_model("add", _AdditionArgs, "Add two integer values.")
    deltas: list[str] = []
    result: ToolCallResult | None = None
    async for event in tool_llm_call_stream(
        "Say one short sentence about what you are about to do, then use the add"
        + " tool to calculate 2 plus 3.",
        [add],
        feature="integration-tool-stream-smoke",
        label=provider.name,
        provider=provider,
        max_tokens=512,
    ):
        if isinstance(event, TextDeltaEvent):
            # Ordering is part of the contract: no text may follow the result.
            assert result is None, "a text delta arrived after the terminal result"
            deltas.append(event.text)
        else:
            assert result is None, "more than one terminal result was yielded"
            result = event

    assert result is not None, "the stream ended without yielding a result"
    # The tool call survived the streamed transport and validated locally.
    assert len(result.tool_calls) == 1, result
    call = result.tool_calls[0]
    assert call.name == "add"
    assert call.validated == _AdditionArgs(left=2, right=3)
    assert not result.invalid_calls
    # Prose really did stream as events rather than arriving in one blob at the
    # end — the whole point of the lane.
    assert deltas, "no text deltas arrived; the interleaving claim is unmeasured"
    assert result.text == "".join(deltas)
    # ``include_usage`` was honoured: real counts, not the nulls a stream
    # reports without it.
    assert result.usage.total_tokens is not None and result.usage.total_tokens > 0, result.usage
    assert result.usage.prompt_tokens is not None and result.usage.prompt_tokens > 0, result.usage


@pytest.mark.asyncio
async def test_anthropic_tool_stream_roundtrip_live() -> None:
    provider = make_provider(
        Provider.ANTHROPIC, model=_ANTHROPIC_MODEL, **_live_credentials(Provider.ANTHROPIC)
    )
    await _assert_tool_stream_roundtrip(provider)


@pytest.mark.asyncio
async def test_vertex_tool_stream_roundtrip_live() -> None:
    provider = make_provider(
        Provider.VERTEX, model=_VERTEX_MODEL, **_live_credentials(Provider.VERTEX)
    )
    await _assert_tool_stream_roundtrip(provider)


@pytest.mark.asyncio
async def test_cerebras_tool_stream_roundtrip_live() -> None:
    """Usage arrives although LiteLLM drops ``stream_options`` on this route.

    Run on the override model: ``gpt-oss-120b`` streamed no text deltas before
    its tool call when measured, which the shared helper's interleaving claim
    would fail on for reasons unrelated to usage.
    """
    provider = make_provider(
        Provider.CEREBRAS, model=_CEREBRAS_MODEL, **_live_credentials(Provider.CEREBRAS)
    )
    await _assert_tool_stream_roundtrip(provider)


@pytest.mark.asyncio
async def test_vertex_forced_tool_stream_reports_usage_live() -> None:
    """A forced tool call streams no prose — and must still report usage.

    The tool-only turn is the case where the terminal result is the *only*
    yielded item, so nothing has reached the consumer before it. It is also
    where ``include_usage`` matters most: without it this turn would log null
    usage and debit the token limiter nothing at all.
    """
    provider = make_provider(
        Provider.VERTEX, model=_VERTEX_MODEL, **_live_credentials(Provider.VERTEX)
    )
    add = ToolDefinition.from_model("add", _AdditionArgs, "Add two integer values.")
    events = [
        event
        async for event in tool_llm_call_stream(
            "Use the add tool to calculate 2 plus 3.",
            [add],
            feature="integration-tool-stream-smoke",
            label="vertex-forced",
            provider=provider,
            tool_choice=ToolName("add"),
            max_tokens=256,
        )
    ]

    assert len(events) == 1, events
    result = events[0]
    assert isinstance(result, ToolCallResult)
    assert result.text is None
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].validated == _AdditionArgs(left=2, right=3)
    assert result.usage.total_tokens is not None and result.usage.total_tokens > 0


# Bedrock is left out, as it is from the tool-stream tests: the live test
# credentials may invoke a model but not stream one (measured 2026-10-29: AWS
# denies ``bedrock:InvokeModelWithResponseStream`` to the test IAM user), so
# its text-stream usage is listed as outstanding in the README until they can.
_TEXT_STREAM_USAGE_PROVIDERS = [
    provider for provider in Provider if provider is not Provider.BEDROCK
]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", _TEXT_STREAM_USAGE_PROVIDERS)
async def test_live_text_stream_reports_usage(provider: Provider) -> None:
    """The plain text stream's record carries the provider's real token counts.

    ``astream_text`` sends ``stream_options={"include_usage": True}`` on every
    route; this measures that each provider accepts the flag (or, as on
    Cerebras, has LiteLLM drop it and reports usage anyway) and that the counts
    reach the call record rather than the nulls a stream reports without it.
    Parametrized over :class:`Provider` on each provider's default model, so a
    provider added later is measured here as soon as its enum member exists;
    only Bedrock is excluded, for the credential reason above.

    Stream-end pricing must produce a positive estimate on paid routes.
    Ollama runs locally and records zero. Wrapper placeholders are ignored.
    """
    built = make_provider(provider, model=None, **_live_credentials(provider))
    with capture_llm_records() as records:
        chunks = [
            chunk
            async for chunk in text_llm_call_stream(
                "Reply with one short sentence about the sea.",
                feature="integration-text-stream-usage",
                label=provider.value,
                provider=built,
                max_tokens=512,
                reasoning_effort=_REASONING_EFFORT.get(provider),
                cache=False,
            )
        ]

    assert chunks, "the stream yielded no text"
    assert len(records) == 1, records
    record = records[0]
    assert record.error is None, record.error
    assert cast("object", record.response) == "".join(chunks)
    usage = record.usage
    assert usage is not None, "the text stream recorded no usage"
    prompt_tokens = usage["prompt_tokens"]
    completion_tokens = usage["completion_tokens"]
    assert prompt_tokens is not None and prompt_tokens > 0, usage
    assert completion_tokens is not None and completion_tokens > 0, usage
    cost = record.approximate_cost
    assert cost == 0 if provider is Provider.OLLAMA else cost is not None and cost > 0, cost
    print(
        f"text-stream usage {provider.value} {built.litellm_model()}: {usage}"
        + f" approximate_cost={record.approximate_cost!r}"
    )


# The routes on which LiteLLM 1.104 refuses ``temperature=0.0``: a GPT-5 model
# with reasoning active, either explicitly (``gpt-5.4-mini`` at ``low``) or by
# the model's own default (``gpt-5-mini`` with no effort passed), and a Claude
# 5.5-era model, which takes no sampling temperature at all. The OpenRouter
# route is refused by OpenRouter itself rather than LiteLLM: its request carries
# ``provider.require_parameters``, and ``openai/gpt-6-luna`` has no endpoint that
# accepts a temperature, so it answers a 404 from its parameter filter (measured
# 2026-11-03). Hard-coded rather than env-overridable: each id is the refusal it
# exists to exercise.
_TEMPERATURE_REFUSING_ROUTES = [
    pytest.param(Provider.OPENAI, "gpt-5.4-mini", "low", id="openai-gpt-5.4-mini-low"),
    pytest.param(Provider.OPENAI, "gpt-5-mini", None, id="openai-gpt-5-mini-default-effort"),
    pytest.param(Provider.ANTHROPIC, "claude-sonnet-5-5", None, id="anthropic-sonnet-5-5"),
    pytest.param(
        Provider.BEDROCK, "global.anthropic.claude-sonnet-5-5", None, id="bedrock-sonnet-5-5"
    ),
    pytest.param(Provider.OPENROUTER, "openai/gpt-6-luna", None, id="openrouter-gpt-6-luna"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "model", "effort"), _TEMPERATURE_REFUSING_ROUTES)
async def test_refused_temperature_zero_is_dropped_live(
    provider: Provider, model: str, effort: str | None
) -> None:
    """``temperature=0.0`` runs on a model that refuses it, and the log says none was sent."""
    built = make_provider(provider, model=model, **_live_credentials(provider))
    with capture_llm_records() as records:
        text = await text_llm_call(
            "Reply with the single word: ok",
            feature="integration-temperature-smoke",
            provider=built,
            temperature=0.0,
            reasoning_effort=effort,
            max_tokens=2048,
        )

    assert text.strip()
    [record] = records
    assert record.error is None
    assert record.temperature is None


@pytest.mark.asyncio
async def test_live_tiny_request_timeout() -> None:
    """An explicit timeout cuts a real provider request with transport retries disabled.

    llmkit's own deadline usually fires first, as a builtin ``TimeoutError``;
    LiteLLM's HTTP timeout, which the value also reaches, raises
    ``APITimeoutError`` when it wins the race. Either is the timeout working.
    """
    from openai import APITimeoutError

    from llmkit.exceptions import LLM_TRANSPORT_ERRORS

    provider = make_provider(Provider.OPENAI, **_live_credentials(Provider.OPENAI))
    with pytest.raises(LLM_TRANSPORT_ERRORS) as caught:
        _ = await text_llm_call(
            "Reply with ok.",
            feature="integration-request-timeout",
            provider=provider,
            timeout=0.001,
            retry=NO_RETRY,
            cache=False,
        )
    assert isinstance(caught.value, (APITimeoutError, TimeoutError)), repr(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", _TEXT_STREAM_USAGE_PROVIDERS)
async def test_live_tool_stream_reports_cost(provider: Provider) -> None:
    """A streamed tool turn records a price from provider usage on every route.

    The tool takes a text argument on purpose. Tool arguments are validated
    strictly, so a number written as text is rejected for an ``int`` field (the
    structured-output contract audit's item 15, shipped as a breaking change).
    Ollama's default model wrote the integer ``add`` tool's arguments as text in
    6 of 10 direct calls (measured 2026-11-03). The streamed lane could not
    re-ask then, so an integer tool made this test fail intermittently on
    Ollama; a re-ask now repairs most such rounds but adds a request and can
    still fail twice.
    The test measures price recording and never reads the arguments, so do not
    reintroduce an integer tool here. ``tool_choice`` stays unset because the
    Ollama route cannot force a tool.
    """
    built = make_provider(provider, model=None, **_live_credentials(provider))
    lookup = ToolDefinition.from_model("lookup", _LookupArgs, "Look up a stored value by its key.")
    with capture_llm_records() as records:
        events = [
            event
            async for event in tool_llm_call_stream(
                "Use the lookup tool to fetch the stored value for key 'answer'.",
                [lookup],
                feature="integration-tool-stream-cost",
                provider=built,
                max_tokens=512,
                reasoning_effort=_REASONING_EFFORT.get(provider),
            )
        ]
    assert events
    assert len(records) == 1, records
    assert records[0].error is None
    cost = records[0].approximate_cost
    assert cost == 0 if provider is Provider.OLLAMA else cost is not None and cost > 0, cost
    print(f"tool-stream cost {provider.value} {built.litellm_model()}: {cost!r}")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", list(Provider), ids=[p.value for p in Provider])
async def test_schema_backed_constraints_live(provider: Provider) -> None:
    """Measure pattern/const generation and local authority on each shipped route.

    Adds one paid call per provider to the weekly live suite; a provider rejecting
    this guidance is a failure, rather than evidence inferred from offline parsing.
    """
    built = make_provider(provider, **_live_credentials(provider))
    await _assert_schema_backed_constraints(built, _REASONING_EFFORT.get(provider))


@pytest.mark.asyncio
async def test_schema_backed_constraints_gemini_json_live() -> None:
    built = make_provider(
        Provider.GOOGLE, gemini_structured_output="json", **_live_credentials(Provider.GOOGLE)
    )
    await _assert_schema_backed_constraints(built, _REASONING_EFFORT.get(Provider.GOOGLE))


async def _assert_schema_backed_constraints(
    provider: LLMProviderInterface, effort: str | None
) -> None:
    model = model_from_json_schema(
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "code": {"type": "string", "pattern": "^[0-9]{3}$"},
                "status": {"type": "string", "const": "ok"},
            },
            "required": ["code", "status"],
        },
        name="SchemaBackedProbe",
    )
    result = await structured_llm_call(
        'Return exactly {"code":"123","status":"ok"}.',
        model,
        feature="integration-smoke",
        label="schema-backed-constraints",
        provider=provider,
        reasoning_effort=effort,
        max_tokens=1024,
    )
    assert result.root == {"code": "123", "status": "ok"}


@pytest.mark.asyncio
async def test_live_ollama_buffered_integer_tool() -> None:
    """The shipped default model can request strictly typed integer arguments.

    Uses the default retry policy, including its one validation repair re-ask.
    The streamed cost check intentionally measures a different, text-only tool.
    """
    built = make_provider(Provider.OLLAMA, model=None, **_live_credentials(Provider.OLLAMA))
    add = ToolDefinition.from_model("add", _AdditionArgs, "Add two integer values.")
    result = await tool_llm_call(
        "Use the add tool to calculate 2 plus 3.",
        [add],
        feature="integration-ollama-buffered-integer-tool",
        provider=built,
        max_tokens=512,
    )
    assert len(result.tool_calls) == 1, result
    assert result.tool_calls[0].name == "add"
    assert result.tool_calls[0].validated == _AdditionArgs(left=2, right=3)
    assert not result.invalid_calls


# --- service tier -------------------------------------------------------------
#
# Each row of the README's "Service tier" table that llmkit forwards or
# translates is measured here against the live provider: the request is
# accepted, and the call record carries the tier the provider reported serving
# (``None`` where the provider reports none). The rows llmkit refuses before
# sending are pinned offline in tests/providers/test_service_tier_translation.py
# and tests/providers/test_vertex_service_tier.py. Two tests below re-measure
# provider behaviour the table rests on, so a provider or LiteLLM change is
# noticed: Bedrock's 400 for a tier its model does not offer (why llmkit
# forwards the portable names without checking the model), and LiteLLM
# dropping Vertex's "auto" without a word (why llmkit refuses it).


async def _tier_roundtrip(
    provider: Provider, model: str, tier: str, *, vertex_location: str | None = None
) -> str | None:
    """Send one small text call asking for *tier*; return the served tier recorded.

    *vertex_location* overrides the configured Vertex location, for a tier
    Vertex offers only in some locations.
    """
    credentials = _live_credentials(provider)
    if vertex_location is not None:
        credentials["vertex_location"] = vertex_location
    built = make_provider(provider, model=model, **credentials)
    with capture_llm_records() as records:
        text = await text_llm_call(
            "Reply with the single word: ok",
            feature="integration-service-tier",
            label=f"{provider.value}-{tier}",
            provider=built,
            service_tier=tier,
            retry=NO_RETRY,
        )
    assert text.strip(), text
    [record] = records
    assert record.error is None, record.error
    assert record.requested_service_tier == tier
    return record.served_service_tier


_SERVED_TIER_CASES = [
    # (provider, model, tier, served tier the provider reports)
    pytest.param(Provider.OPENAI, "gpt-4.1-mini", "default", "default", id="openai-default"),
    pytest.param(Provider.OPENAI, "gpt-4.1-mini", "priority", "priority", id="openai-priority"),
    # Flex is offered per model: gpt-4.1-mini answers it with a 400, gpt-5-mini serves it.
    pytest.param(Provider.OPENAI, "gpt-5-mini", "flex", "flex", id="openai-flex"),
    pytest.param(
        Provider.GOOGLE, "gemini-3.1-flash-lite", "default", "default", id="google-default"
    ),
    pytest.param(Provider.GOOGLE, "gemini-3.1-flash-lite", "flex", "flex", id="google-flex"),
    pytest.param(
        Provider.GOOGLE, "gemini-3.1-flash-lite", "priority", "priority", id="google-priority"
    ),
    pytest.param(
        Provider.OPENROUTER,
        "google/gemini-3.1-flash-lite",
        "priority",
        "priority",
        id="openrouter-gemini-priority",
    ),
    pytest.param(
        Provider.OPENROUTER,
        "google/gemini-3.1-flash-lite",
        "flex",
        "flex",
        id="openrouter-gemini-flex",
    ),
    # Bedrock offers tiers per model: Claude Haiku 4.5 takes only "default".
    pytest.param(Provider.BEDROCK, _BEDROCK_MODEL, "default", "default", id="bedrock-default"),
    # Anthropic reports its capacity tier, "standard", for an ordinary request.
    pytest.param(
        Provider.ANTHROPIC, "claude-sonnet-4-6", "default", "standard", id="anthropic-default"
    ),
    pytest.param(Provider.ANTHROPIC, "claude-sonnet-4-6", "auto", "standard", id="anthropic-auto"),
    # "priority" is fast mode on Anthropic; the served value is usage.speed.
    pytest.param(
        Provider.ANTHROPIC, "claude-opus-5-5", "priority", "fast", id="anthropic-priority-fast"
    ),
    # Vertex, in the configured location, from LiteLLM 1.112.0 (which sends the tier
    # as a request header). _VERTEX_MODEL must be a Gemini id: VERTEX_SMOKE_MODEL can
    # point it at a partner model, which llmkit refuses a tier on. Flex is measured
    # separately, in "global", because Vertex does not offer it in every location.
    pytest.param(Provider.VERTEX, _VERTEX_MODEL, "priority", "priority", id="vertex-priority"),
    # "default" is sent as a request with no tier; Vertex reports the standard lane.
    pytest.param(Provider.VERTEX, _VERTEX_MODEL, "default", "default", id="vertex-default"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "model", "tier", "served"), _SERVED_TIER_CASES)
async def test_service_tier_is_served_live(
    provider: Provider, model: str, tier: str, served: str
) -> None:
    assert await _tier_roundtrip(provider, model, tier) == served


_FORWARDED_UNCONFIRMED_CASES = [
    # Accepted, but the provider reports no served tier: "forwarded, not confirmed".
    pytest.param(Provider.DEEPSEEK, "deepseek-chat", id="deepseek"),
    # Not measured when the setting shipped (no credentials); forwarded on the
    # rule that a provider accepting the request is forwarded to. A 400 here
    # means the provider rejects the tier, and llmkit should refuse it instead.
    pytest.param(Provider.MOONSHOT, _MOONSHOT_MODEL, id="moonshot"),
    pytest.param(Provider.ALIBABA, _ALIBABA_MODEL, id="alibaba"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "model"), _FORWARDED_UNCONFIRMED_CASES)
async def test_service_tier_is_accepted_live(provider: Provider, model: str) -> None:
    """The provider accepts a request carrying the tier; what it served is not asserted."""
    _ = await _tier_roundtrip(provider, model, "priority")


@pytest.mark.asyncio
async def test_openrouter_reports_the_tier_it_served_live() -> None:
    """OpenRouter forwards any value and reports what it served, which can differ.

    An OpenAI model behind OpenRouter reports "default" for a "priority"
    request; the record shows both, so the README's requested-versus-served
    scan finds it.
    """
    served = await _tier_roundtrip(Provider.OPENROUTER, "openai/gpt-4.1-mini", "priority")
    assert served == "default"


@pytest.mark.asyncio
async def test_vertex_serves_flex_in_the_global_location_live() -> None:
    """Vertex serves and reports flex in "global", whatever location the suite is configured for.

    Vertex does not offer flex in every location: in "us" it answered with a
    400 ("Flex API is not supported for project: ... or selected region.",
    measured 2026-12-15), so llmkit forwards flex without checking the location
    and this case pins the one where it is served.
    """
    served = await _tier_roundtrip(Provider.VERTEX, _VERTEX_MODEL, "flex", vertex_location="global")
    assert served == "flex"


@pytest.mark.asyncio
async def test_vertex_auto_is_served_on_the_standard_lane_live() -> None:
    """Canary for the Vertex "auto" refusal: LiteLLM drops "auto" and Vertex serves the standard lane.

    llmkit refuses "auto" on Vertex because LiteLLM sends a request with no tier
    for it. If this starts reporting another tier, LiteLLM has begun sending
    "auto" as something, and the refusal should be revisited. The "standard"
    refusal cannot be watched this way: a dropped and an honoured standard
    request both report the standard lane, so that refusal rests on reading
    LiteLLM's source.
    """
    credentials = _live_credentials(Provider.VERTEX)
    response = await litellm.acompletion(
        model=f"vertex_ai/{_VERTEX_MODEL}",
        messages=[{"role": "user", "content": "Reply with the single word: ok"}],
        service_tier="auto",
        vertex_project=credentials.get("vertex_project"),
        vertex_location=credentials.get("vertex_location"),
    )
    assert getattr(response, "service_tier", None) == "default", response


@pytest.mark.asyncio
async def test_bedrock_answers_an_unoffered_tier_with_a_400_live() -> None:
    """Bedrock decides tiers per model and says so loudly; llmkit forwards the portable names."""
    built = make_provider(
        Provider.BEDROCK, model=_BEDROCK_MODEL, **_live_credentials(Provider.BEDROCK)
    )
    with pytest.raises(BadRequestError, match="service tier"):
        _ = await text_llm_call(
            "Reply with the single word: ok",
            feature="integration-service-tier",
            provider=built,
            service_tier="priority",
            retry=NO_RETRY,
        )
