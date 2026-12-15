"""The three-layer per-call option merge (config < options < explicit keyword).

A feature module builds one :class:`LLMCallOptions` and passes it as
``options=`` to every call function (:func:`~llmkit.structured_llm_call`,
:func:`~llmkit.text_llm_call`, :func:`~llmkit.text_llm_call_stream`,
:func:`~llmkit.tool_llm_call`, :func:`~llmkit.tool_llm_call_stream`,
:func:`~llmkit.decision_llm_call`, and the sync wrappers) instead of repeating
the same per-call keyword block at each site. The decision pair honours only
``model``, ``timeout`` and ``retry`` and refuses a bundle that sets a chat-only
field. This module owns only the *merge*: collapsing the three precedence
layers — the provider the call runs on (the registered one, or ``provider``),
a shared ``LLMCallOptions``, and the explicit per-call keywords — into the
single :class:`ResolvedCallArgs` shape every call function forwards to the
transport. It carries no logging or transport concern; those live in
:mod:`llmkit.capture` and :mod:`llmkit.calls`.

"Explicitly passed" is a structural fact here, not a guess: every mergeable
call-function keyword defaults to :data:`UNSET`, so a keyword that arrives as
anything else — including a value equal to the old default, and including
``None`` — was passed by the caller and wins outright. The merge never
compares values to infer intent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from enum import Enum
from typing import override

from llmkit._durations import duration
from llmkit._types import ReasoningEffort, ServiceTier, ServiceTierRequest
from llmkit.providers import LLMProviderInterface, Provider
from llmkit.retry import DEFAULT_RETRY_POLICY, RetryPolicy


class Unset(Enum):
    """The type of the :data:`UNSET` sentinel — "this argument was not passed".

    A single-member ``Enum`` rather than a bare ``object()`` so the type
    checker can narrow ``x is not UNSET`` precisely: an unset value is typed
    ``Literal[Unset.UNSET]`` and a passed one is its real type, so the merge
    helper resolves to the right branch with no ``cast``. Public on purpose:
    it appears in the call functions' and :class:`LLMCallOptions`' signatures,
    and a caller's own typed wrapper can declare ``temperature: float | None
    | Unset = UNSET`` and forward unconditionally. Test with ``is``/``is not``
    only —
    ``UNSET`` is truthy, and truthiness on e.g. ``float | Unset`` is a bug
    either way (``0.0`` is falsy too).
    """

    UNSET = "unset"

    @override
    def __repr__(self) -> str:
        # ``help()``, ``inspect.signature``, and dataclass reprs all render
        # the default via ``repr``; "UNSET" reads as the sentinel it is,
        # where the generated "<Unset.UNSET: 'unset'>" reads as leaked
        # machinery.
        return "UNSET"


#: The "this argument was not passed" sentinel. An unset call-function keyword
#: defers to :class:`LLMCallOptions`, then to the true default (and, for the
#: config-backed fields, through it to the provider the call runs on). An unset
#: options field defers to the same chain minus itself — it never clobbers a
#: config value with a default.
UNSET = Unset.UNSET


@dataclass(frozen=True, repr=False)
class LLMCallOptions:
    """A reusable bundle of the per-call keyword arguments.

    Opt-in ergonomics for the call functions
    (:func:`structured_llm_call`, :func:`structured_llm_call_sync`,
    :func:`text_llm_call`, :func:`text_llm_call_sync`,
    :func:`text_llm_call_stream`, :func:`text_llm_call_stream_sync`,
    :func:`tool_llm_call`, :func:`tool_llm_call_sync`,
    :func:`tool_llm_call_stream`, :func:`tool_llm_call_stream_sync`,
    :func:`decision_llm_call` and :func:`decision_llm_call_sync`): a feature
    module builds one
    ``LLMCallOptions`` once and passes it as ``options=`` to every call,
    instead of repeating the same keyword block at each site. The flat
    keyword path is untouched — pass no ``options`` and nothing changes.

    Numeric settings are validated when a call uses this bundle: ``timeout``
    is finite and nonnegative, ``max_tokens`` is a positive integer, and
    ``temperature`` is finite with no range restriction. Each accepts ``None``;
    bools and values outside these domains raise ``ValueError``. Streams
    validate on first iteration.

    Every field is **optional and unset by default** (the :data:`UNSET`
    sentinel, not ``None``): an unset field defers to the per-call keyword,
    which in turn defers, for ``model`` / ``reasoning_effort`` /
    ``service_tier`` (each a client-wide default you can override per call),
    to the provider the call runs on: the one built from the configured
    :class:`~llmkit.LLMClientConfig`, or a ``provider`` given here or per
    call. This is what makes "unset option does not clobber config" work —
    only a field you *set* on the options participates in the merge.
    Precedence, lowest to highest:
    **config < options < explicit per-call keyword** — exactly, because the
    call functions' keywords also default to :data:`UNSET`, any keyword you
    pass (including ``None``, including a value equal to the documented
    default) overrides the matching options field. ``dataclasses.replace(
    opts, model=UNSET)`` legally *unsets* a field again; that is contract,
    not accident.

    ``feature`` is deliberately **not** part of this bundle: it stays a
    required per-call keyword as a telemetry forcing function (it scopes the
    per-call log filenames and ``index.jsonl`` grouping operators grep), so
    it cannot be defaulted-away into a shared object and forgotten.

    Attributes:
        temperature: Sampling temperature. Unset defers to the per-call
            ``temperature`` keyword, then to :data:`DEFAULT_TEMPERATURE`
            (``None``): no ``temperature`` kwarg is forwarded and the
            provider's default sampling stands. An explicit ``None`` means
            the same. A number is forwarded; where the model refuses it as
            unsupported, the request is re-issued once without it and the
            call record shows ``None``.
        model: Model override. Unset defers to the per-call ``model``
            keyword, then to the provider default.
        max_tokens: Completion-length cap. Unset defers to the per-call
            ``max_tokens`` keyword (uncapped when also unset).
        reasoning_effort: Provider reasoning/thinking effort. Unset defers
            to the per-call keyword, then to the ``reasoning_effort`` of the
            provider the call runs on (the registered one, or ``provider``).
        retry: Transient-error retry budget. Unset defers to the per-call
            ``retry`` keyword (:data:`~llmkit.DEFAULT_RETRY_POLICY`).
        provider: Provider for the call: a :class:`~llmkit.Provider` member,
            built from environment credentials for the call, or an instance
            from :func:`~llmkit.make_provider` when the call needs its own key
            or model. A plain string such as ``"openai"`` raises
            ``TypeError``. Unset defers to the per-call ``provider`` keyword,
            then to the registered provider.
        cache: Whether the call reads and writes the configured response
            cache (:func:`~llmkit.configure_llm_cache`). Unset defers to the
            per-call ``cache`` keyword, then to ``True``; ``False`` bypasses
            both lookup and store. Read by the buffered families
            (:func:`structured_llm_call`, :func:`text_llm_call` and their sync
            wrappers) and :func:`text_llm_call_stream` with its sync form; the
            tool families ignore it.
        timeout: Seconds for one provider round trip, a deadline llmkit
            enforces (for a stream, on opening it and on each wait for the
            next chunk) and also forwards to LiteLLM. Unset or ``None`` sets
            no deadline and sends no timeout keyword; LiteLLM supplies its
            default.
        schema_repairs: How many in-call schema-repair re-asks instructor
            may make within one outer attempt of a structured call, after a
            genuine parse failure only. Unset defers to the per-call
            ``schema_repairs`` keyword, then to
            :data:`DEFAULT_SCHEMA_REPAIRS` (one). ``0`` makes one provider
            send per outer attempt; it does not disable validation, and a
            failed parse still draws on ``retry``'s validation allowance.
            Read only by :func:`structured_llm_call` and its sync form; the
            other families ignore a valid value, but every family rejects an
            invalid one before any request: anything but a non-negative
            ``int`` (a ``bool``, a float such as ``1.0``, a negative value)
            raises ``ValueError``, the rule :class:`~llmkit.RetryPolicy`
            applies to its attempt counts.
        service_tier: The provider service tier to ask for (see
            :data:`~llmkit.ServiceTier`). Unset defers to the per-call
            ``service_tier`` keyword, then to the ``service_tier`` of the
            provider the call runs on (set through
            :class:`~llmkit.LLMClientConfig`). An explicit ``None`` asks for
            no tier, even when the provider has one configured. A value must
            be a non-empty string or ``None``; anything else raises
            ``ValueError`` before any request, and a tier the route cannot
            honour raises :class:`~llmkit.ServiceTierUnsupportedError`.
    """

    temperature: float | None | Unset = UNSET
    model: str | None | Unset = UNSET
    max_tokens: int | None | Unset = UNSET
    reasoning_effort: ReasoningEffort | None | Unset = UNSET
    retry: RetryPolicy | Unset = UNSET
    provider: LLMProviderInterface | Provider | None | Unset = UNSET
    cache: bool | Unset = UNSET
    timeout: float | None | Unset = UNSET
    schema_repairs: int | Unset = UNSET
    service_tier: ServiceTier | None | Unset = UNSET

    @override
    def __repr__(self) -> str:
        # Only the fields actually set: ``LLMCallOptions(temperature=0.9)``,
        # not a row of ``=UNSET`` entries drowning the one value a user debugging
        # a merge is looking for. (Generated repr suppressed via
        # ``repr=False``; ``field(repr=False)`` would wrongly hide set
        # fields too.)
        set_fields = ", ".join(
            f"{f.name}={getattr(self, f.name)!r}"
            for f in fields(self)
            if getattr(self, f.name) is not UNSET
        )
        return f"{type(self).__name__}({set_fields})"


@dataclass(frozen=True, slots=True)
class ResolvedCallArgs:
    """The per-call arguments after merging ``options`` with the keywords.

    The single shape every call function forwards to the transport once the
    three-layer precedence (config < options < explicit keyword) has been
    collapsed. Public-named because it crosses a module boundary into
    :mod:`llmkit.calls`; it is not part of the package's public surface.
    """

    temperature: float | None
    model: str | None
    max_tokens: int | None
    reasoning_effort: ReasoningEffort | None
    retry: RetryPolicy
    provider: LLMProviderInterface | Provider | None
    cache: bool
    timeout: float | None
    schema_repairs: int
    #: The merged tier setting: :data:`UNSET` when neither the keyword nor the
    #: options set one, so the provider's configured tier still applies, and
    #: ``None`` when the caller asked for no tier. Kept distinct here because,
    #: unlike ``reasoning_effort``, an explicit ``None`` cancels a configured
    #: default.
    service_tier: ServiceTier | None | Unset = UNSET
    #: The tier the call will send, with the provider's translation of it;
    #: filled by the call preamble once the provider is known, ``None`` when
    #: no tier applies.
    tier_request: ServiceTierRequest | None = None


def resolve_call_args(
    options: LLMCallOptions | None,
    *,
    temperature: float | None | Unset,
    model: str | None | Unset,
    max_tokens: int | None | Unset,
    reasoning_effort: ReasoningEffort | None | Unset,
    retry: RetryPolicy | Unset,
    provider: LLMProviderInterface | Provider | None | Unset,
    cache: bool | Unset,
    timeout: float | None | Unset,
    schema_repairs: int | Unset = UNSET,
    service_tier: ServiceTier | None | Unset = UNSET,
) -> ResolvedCallArgs:
    """Merge ``options`` under the explicit per-call keywords.

    The shared seam all the call functions funnel through, so the
    precedence is defined in exactly one place. The keyword arguments arrive
    exactly as the call function received them — :data:`UNSET` when the
    caller didn't pass them — and for each field the rule is:

    * a keyword that was passed (is not :data:`UNSET`) wins outright,
      whatever its value (highest precedence);
    * otherwise a field that is *set* on ``options`` is used;
    * otherwise the true default stands (:data:`DEFAULT_TEMPERATURE`,
      :data:`~llmkit.DEFAULT_RETRY_POLICY`, ``True`` for ``cache``,
      :data:`DEFAULT_SCHEMA_REPAIRS` for ``schema_repairs``, ``None``
      for the rest — ``model`` and ``reasoning_effort`` then fall to the
      provider the call runs on, the registered one or ``provider``; unset
      ``timeout`` sends no keyword).

    For ``temperature`` specifically, the default is ``None``: llmkit
    chooses no temperature, the transport forwards **no** ``temperature``
    kwarg, and the provider's default sampling applies. An explicit ``None``
    resolves the same way. An explicit number is forwarded, except that a
    model refusing it as unsupported gets the request re-issued once without
    it (see :func:`llmkit._litellm._acompletion`).

    Resolved ``timeout`` must be a finite nonnegative number, ``max_tokens``
    a positive integer, and ``temperature`` a finite number with no range
    restriction. Each accepts ``None`` and rejects bools with ``ValueError``.
    These checks occur when a call uses the options, before any request.

    The resolved ``schema_repairs`` is checked here, before the call is
    claimed from an enclosing retry loop and before any request: anything
    but a non-negative ``int`` raises ``ValueError``. There is no upper bound.

    ``service_tier`` is the one field whose unset state survives the merge:
    an unset tier stays :data:`UNSET` so the provider's configured tier can
    apply later, while an explicit ``None`` means "no tier" and overrides it.
    A set value must be a non-empty string or ``None``; anything else raises
    ``ValueError`` here.

    ``options=None`` is simply an all-unset options, so the flat-kwarg path
    resolves to the same values as before options existed. The true defaults
    are applied here and only here — the call signatures carry :data:`UNSET`,
    not copies of the defaults, so the two can never drift.
    """
    opts = options if options is not None else _ALL_UNSET_OPTIONS
    return ResolvedCallArgs(
        temperature=_check_temperature(_pick(temperature, opts.temperature, DEFAULT_TEMPERATURE)),
        model=_pick(model, opts.model, None),
        max_tokens=_check_max_tokens(_pick(max_tokens, opts.max_tokens, None)),
        reasoning_effort=_pick(reasoning_effort, opts.reasoning_effort, None),
        retry=_pick(retry, opts.retry, DEFAULT_RETRY_POLICY),
        provider=_pick(provider, opts.provider, None),
        cache=_pick(cache, opts.cache, True),
        timeout=_check_timeout(_pick(timeout, opts.timeout, None)),
        schema_repairs=_check_schema_repairs(
            _pick(schema_repairs, opts.schema_repairs, DEFAULT_SCHEMA_REPAIRS)
        ),
        service_tier=_check_service_tier(_pick(service_tier, opts.service_tier, UNSET)),
    )


def _check_schema_repairs(value: object) -> int:
    """Return *value* if it is a usable repair allowance, else raise.

    The rule :class:`~llmkit.RetryPolicy` applies to its attempt counts, with
    a floor of zero: ``type(...) is int`` (not ``isinstance``) refuses
    ``bool``, which would otherwise read as one repair, and floats such as
    ``1.0``.
    """
    if type(value) is not int or value < 0:
        raise ValueError(f"schema_repairs must be >= 0 (an int, not a bool), got {value!r}")
    return value


def _pick[V](keyword: V | Unset, option: V | Unset, default: V) -> V:
    """Resolve one field: passed keyword > set option > true default.

    Structural identity checks only — no value equality, so a keyword whose
    value happens to equal the default is still recognized as passed, and a
    ``RetryPolicy`` equal to the default still wins.
    """
    if keyword is not UNSET:
        return keyword
    if option is not UNSET:
        return option
    return default


#: The shared default sampling temperature for the call functions — the value
#: a call resolves to when neither the ``temperature`` keyword nor ``options``
#: supplies one. ``None``: llmkit chooses no temperature, so no
#: ``temperature`` kwarg is forwarded and the provider's default stands
#: (Google is retiring sampling parameters on Gemini, and a default value
#: would make every call fail there). Public so callers can reference the
#: real default; applied in :func:`resolve_call_args` (the signatures carry
#: :data:`UNSET` instead), so it has exactly one definition site.
DEFAULT_TEMPERATURE: float | None = None

#: The default in-call schema-repair allowance for a structured call: how many
#: times instructor may re-ask, within one outer attempt, after the answer
#: fails to parse. One re-ask means a persistently malformed answer costs two
#: provider sends per outer attempt. Only a genuine parse failure is re-asked;
#: a truncated completion, a transport or a permanent provider error never is,
#: whatever the allowance. Applied in :func:`resolve_call_args` when neither the
#: ``schema_repairs`` keyword nor ``options`` supplies one.
DEFAULT_SCHEMA_REPAIRS: int = 1

# Shared all-unset instance for the ``options=None`` path, so resolving the
# flat-keyword call doesn't allocate a throwaway options object per call.
_ALL_UNSET_OPTIONS = LLMCallOptions()


def _check_service_tier(value: object) -> str | None | Unset:
    """Return *value* if it is a usable tier setting, else raise ``ValueError``.

    A usable setting is :data:`UNSET`, ``None``, or a non-empty string;
    :class:`~llmkit.LLMClientConfig` checks its own field the same way.
    """
    if value is UNSET:
        return UNSET
    if value is None:
        return None
    if isinstance(value, str) and value:
        return value
    raise ValueError(f"service_tier must be a non-empty string or None, got {value!r}")


def _check_timeout(value: object) -> float | None:
    return None if value is None else duration(value, "timeout")


def _check_max_tokens(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise ValueError("max_tokens must be a positive integer (not a bool) or None")
    return value


def _check_temperature(value: object) -> float | None:
    if value is None:
        return None
    message = "temperature must be a finite number (not a bool) or None"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(message)
    try:
        valid = math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(message)
    return value
