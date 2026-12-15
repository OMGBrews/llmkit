"""Gemini Enterprise Agent Platform (formerly Vertex AI) LLM provider."""

from __future__ import annotations

import re
from importlib.metadata import version
from typing import ClassVar, override

import instructor

from llmkit._types import ReasoningEffort, ServiceTier
from llmkit.providers._gemini import direct_reasoning_kwargs
from llmkit.providers.base import (
    BaseProvider,
    LLMClientConfig,
    require_google_auth_sdk,
    resolve_gemini_structured_output,
)

#: The tiers forwarded on a Gemini model, compared lower-cased.
_VERTEX_FORWARDED_TIERS = frozenset({"priority", "flex", "default"})

#: The first LiteLLM release that sends ``"priority"`` and ``"flex"`` to Vertex
#: as the ``X-Vertex-AI-LLM-Shared-Request-Type`` header: the 1.111.1 wheel has
#: neither the header name nor ``VERTEX_SHARED_REQUEST_TIERS``, the 1.112.0
#: wheel has both, and PyPI lists no stable release between them (inspected
#: 2026-12-15). Earlier releases send the tier in the request body.
_FIRST_HEADER_RELEASE = (1, 112, 0)
_FIRST_HEADER_RELEASE_TEXT = ".".join(str(part) for part in _FIRST_HEADER_RELEASE)

#: A final release, optionally a post-release; pre-releases and dev builds do not match.
_RELEASE = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:\.post\d+)?")


def _litellm_sends_vertex_tier_header() -> bool:
    """Whether the installed LiteLLM is at least the first header-sending release.

    Reads the installed distribution's version without importing LiteLLM.
    Any version that is not a three-part final release, or a post-release of
    one, counts as too old: a pre-release or dev build of 1.112.0 may predate
    the header, so an unrecognised version refuses rather than sends.
    """
    match = _RELEASE.fullmatch(version("litellm"))
    if match is None:
        return False
    release = (int(match[1]), int(match[2]), int(match[3]))
    return release >= _FIRST_HEADER_RELEASE


def _is_tuned_endpoint(model: str) -> bool:
    """Whether *model* names a tuned Gemini endpoint, LiteLLM's ``gemini/<endpoint id>`` form.

    The same test LiteLLM's Gemini transform uses to tell a tuned endpoint
    from a base model: a ``gemini/`` prefix whose name does not start with
    ``gemini-``.
    """
    prefix, _, name = model.partition("/")
    return prefix == "gemini" and not name.startswith("gemini-")


class VertexProvider(BaseProvider):
    """Google's Agent Platform LLM provider.

    Routes Gemini through Google's Agent Platform (``vertex_ai/<model>``) — the enterprise path to
    the same Gemini models the direct :class:`~llmkit.providers.google.GoogleProvider` reaches
    through Google AI Studio (``gemini/<model>``). The relationship mirrors Anthropic-direct vs
    Bedrock: same underlying model, but a different routing namespace, a different credential
    story, and a region knob that controls data residency.

    Like Bedrock, Google's Agent Platform does **not** authenticate with a bearer ``api_key``:
    LiteLLM mints and refreshes a Google OAuth access token from the standard **Application Default
    Credentials (ADC)** chain (``gcloud auth application-default login``,
    ``GOOGLE_APPLICATION_CREDENTIALS``, or a workload-identity/metadata-server token). This
    provider therefore carries no secret — only the non-secret routing fields ``vertex_project``
    and ``vertex_location``, and each only when set; the credentials stay in the ambient chain and
    never pass through :class:`~llmkit.LLMClientConfig`. When both are left unset they resolve from
    the environment (``VERTEXAI_PROJECT`` / ``VERTEXAI_LOCATION``), with the location otherwise
    falling back to LiteLLM's default, ``us-central1``, which does not serve the default model.

    ``vertex_location`` is the **data-processing residency** control: it selects the endpoint where
    the request is processed. LiteLLM derives three shapes from it —
    ``https://aiplatform.googleapis.com`` for ``"global"``,
    ``https://aiplatform.<geo>.rep.googleapis.com`` for a multi-region geography (``"us"``,
    ``"eu"``), else ``https://<location>-aiplatform.googleapis.com``. Pass a regional value (e.g.
    ``"europe-west4"``, ``"asia-northeast1"``) to pin in-region processing; the ``"global"``
    endpoint gives no residency guarantee. Note Gemini availability is **region-specific**, so a
    region chosen for residency may not host every model. The ``gemini-3.1-flash-lite`` default is
    served through the ``"global"``, ``"us"``, and ``"eu"`` multi-region endpoints; use ``"us"``
    for the maintained default configuration when a global endpoint is unsuitable. A model not
    deployed in the region fails with an Agent Platform ``400 FAILED_PRECONDITION`` ("Precondition
    check failed."), an *availability* error distinct from auth/permission failures; pass a
    ``model`` the region actually serves.

    **Two accepted edges, and both can override that residency pin.** This
    provider sends no ``api_base`` — the endpoint derives from
    ``vertex_location``, and computing it here would be the gateway-shaped work
    llmkit does not do (``PRINCIPLES.md``; the same reason Bedrock, and Google
    AI Studio with nothing configured, are excluded from endpoint ownership).
    So LiteLLM's own resolution stays in charge, with two consequences.

    *(1) An ambient endpoint value outranks the pinned location.* LiteLLM
    resolves ``api_base or litellm.api_base or get_secret("VERTEXAI_API_BASE")``
    (``litellm/main.py``), and the module global outranks the variable. The
    resolved value does not swap the host into the derived URL — it **replaces
    the URL**, composed as ``"{value}:{action}"`` — so project, location and
    model all vanish, and the ADC-minted ``Authorization: Bearer ya29.…`` rides
    to the new host. With the current default and ``vertex_location="us"``::

        nothing ambient     -> https://aiplatform.us.rep.googleapis.com/v1
                               /projects/<p>/locations/us/publishers
                               /google/models/gemini-3.1-flash-lite:generateContent
        VERTEXAI_API_BASE=https://hijacked.invalid/v1
                            -> https://hijacked.invalid/v1:generateContent

    A value carrying a path or trailing slash redirects silently, as above; a
    **bare host** instead fails loudly (``Invalid port: 'generateContent'``) and
    sends nothing. ``VERTEX_API_BASE`` (no ``AI``) is embeddings-only and does
    not affect completions. Note ``get_secret`` also consults a configured
    LiteLLM key-management backend, so the surface is wider than an environment
    variable and ``printenv`` is not a sufficient check.

    *(2) LiteLLM may itself move the call out of the pinned location*, with no
    ambient value involved: it reroutes to a model's first ``supported_regions``
    entry when its shipped cost map lists regions excluding the pinned one,
    warning only on the verbose logger. The ``gemini-3.1-flash-lite`` default
    must use a supported multi-region endpoint (``"global"``, ``"us"`, or
    ``"eu"``); the installed LiteLLM cost map remains dependency data, not a
    guarantee.

    Structured output defaults to ``instructor.Mode.JSON_SCHEMA`` — Gemini's
    native JSON-schema mode, the same mode the direct ``GoogleProvider`` pins,
    for the same reason: the underlying model is Gemini. Note instructor's
    ``Mode.VERTEXAI_JSON`` / ``Mode.VERTEXAI_TOOLS`` are deliberately **not**
    used: they target instructor's native ``from_vertexai`` client (the
    ``google-cloud-aiplatform`` SDK), not this library's ``from_litellm`` call
    seam — the same kind of mismatch that rules out ``Mode.BEDROCK_JSON`` for
    Bedrock. Over LiteLLM the working Gemini modes are ``JSON_SCHEMA`` and
    ``JSON`` (instructor auto-mode would fall back to ``Mode.TOOLS``, which
    measurably regresses Gemini structured output to empty/invalid shapes).

    The strategy is host-selectable via the ``structured_output`` argument
    (``LLMClientConfig.gemini_structured_output``), because Gemini's native
    ``JSON_SCHEMA`` path is a measured **repetition-loop trap**. That path is
    grammar-constrained decoding: a token mask enforces the schema, but once the
    model starts to loop the mask blocks exactly the tokens that would break the
    pattern, so the call spins until ``max_tokens`` kills it. PIA Maker measured
    **67-83%** first-attempt runaway under ``JSON_SCHEMA`` versus **0%** under
    ``Mode.JSON`` on real production prompts (interleaved arms, same
    model/schema/prompt bytes; 2026-07-15).

    - ``structured_output="schema"`` (default) keeps ``Mode.JSON_SCHEMA``:
      server-side *schema* enforcement, and the pre-existing wire shape exactly.
    - ``structured_output="json"`` switches to ``Mode.JSON``: the response is
      still server-side guaranteed to be JSON *syntax* (the mime-type
      constraint), but the schema moves into the system prompt and is validated
      client-side, with instructor's in-call repair re-ask on a mismatch
      (``schema_repairs``, one by default). This
      gives up server-side *schema* enforcement to escape the loop trap. Choose
      it when a non-trivial schema drives runaway loops on real workloads; the
      cost is an occasional repair round-trip. (``DeepSeekProvider`` pins the
      same ``Mode.JSON`` with the same trade.)

    An unrecognized ``structured_output`` raises ``ValueError`` at construction
    rather than silently falling back.

    ``reasoning_effort`` is translated for Gemini models as on Google AI Studio. Gemini 3.1 models
    think by default, spending reasoning tokens against ``max_tokens``, and cannot turn thinking
    off: ``reasoning_effort="disable"`` raises ``ReasoningEffortUnsupportedError`` before transport
    on Gemini 3 and later and on ``gemini-2.5-pro``, and turns thinking off on other Gemini 2.x
    models. Pass ``reasoning_effort="lowest"`` for the least reasoning each model supports, so a
    small ``max_tokens`` cap doesn't truncate structured output. Partner models (Claude, Llama,
    Mistral and the others LiteLLM dispatches away from its Gemini transform) are not covered by
    this rule: their values are forwarded to LiteLLM unchanged.

    Google's Agent Platform needs the ``google-auth`` library to mint its OAuth token; it ships via
    the ``omg-llmkit[vertex]`` extra rather than the core install, so users of other providers take
    on no Google dependency. It is checked *eagerly* at construction: constructing this provider
    without ``google-auth`` raises a clear "install omg-llmkit[vertex]" error instead of a cryptic
    ``ModuleNotFound`` deep on the first completion.
    """

    _provider_name: ClassVar[str] = "Google Agent Platform"
    _model_prefix: ClassVar[str] = "vertex_ai/"
    # The default strategy, and the value ``__init_subclass__`` requires every
    # concrete provider to name. The *effective* mode is resolved per instance
    # from ``structured_output`` and returned by the ``instructor_mode``
    # property below — the ClassVar stays the declared contract value, never
    # shadowed through ``self`` (which would fail basedpyright and break the
    # ``_mode`` → ``instructor_mode`` pattern for the other providers).
    _mode: ClassVar[instructor.Mode] = instructor.Mode.JSON_SCHEMA
    _default_model: ClassVar[str] = "gemini-3.1-flash-lite"
    _accepted_config_fields: ClassVar[frozenset[str]] = frozenset(
        {"vertex_project", "vertex_location", "gemini_structured_output"}
    )

    def __init__(
        self,
        model: str | None = None,
        vertex_project: str | None = None,
        vertex_location: str | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        structured_output: str = "schema",
        service_tier: ServiceTier | None = None,
    ):
        require_google_auth_sdk(self._provider_name)
        super().__init__(model, reasoning_effort, service_tier)
        self._vertex_project: str | None = vertex_project
        self._vertex_location: str | None = vertex_location
        # Resolve the host-selected strategy once, loudly rejecting a typo.
        self._instructor_mode: instructor.Mode = resolve_gemini_structured_output(structured_output)

    @property
    @override
    def instructor_mode(self) -> instructor.Mode:
        """The instructor mode pinning structured output, per the selected strategy.

        ``"schema"`` (default) yields ``Mode.JSON_SCHEMA``; ``"json"`` yields
        ``Mode.JSON`` — see the class docstring for the repetition-loop-trap
        rationale behind the choice.
        """
        return self._instructor_mode

    @override
    def reasoning_kwargs(self, effort: ReasoningEffort, model: str) -> dict[str, object]:
        """Translate portable effort for Gemini models; forward partner models unchanged.

        Gemini ids follow the Google AI Studio rule (see
        :meth:`~llmkit.providers.google.GoogleProvider.reasoning_kwargs`).
        Partner models, detected with LiteLLM's own
        ``VertexAIPartnerModels.is_vertex_partner_model``, and Claude ids, which
        LiteLLM routes to its Anthropic transform, keep the flat
        ``reasoning_effort`` value: the strict rule does not cover them, and
        ``"lowest"`` is forwarded as ``"disable"`` there.
        """
        from litellm.llms.vertex_ai.vertex_ai_partner_models.main import VertexAIPartnerModels

        if VertexAIPartnerModels.is_vertex_partner_model(model) or "claude" in model.lower():
            return {"reasoning_effort": "disable" if effort == "lowest" else effort}
        return direct_reasoning_kwargs(effort, model)

    @override
    def completion_kwargs(self) -> dict[str, object]:
        """Return Google's Agent Platform routing kwargs forwarded to ``litellm``.

        Only ``vertex_project`` / ``vertex_location`` are sent, and only when
        set; the OAuth credentials resolve from the ambient ADC chain. An empty
        dict leaves project/location resolution to the environment
        (``VERTEXAI_PROJECT`` / ``VERTEXAI_LOCATION``) and Google's default
        region as well.
        """
        kwargs: dict[str, object] = {}
        if self._vertex_project:
            kwargs["vertex_project"] = self._vertex_project
        if self._vertex_location:
            kwargs["vertex_location"] = self._vertex_location
        return kwargs

    @override
    def service_tier_kwargs(self, tier: ServiceTier, model: str) -> dict[str, object]:
        """Forward ``"priority"``, ``"flex"`` and ``"default"`` on Gemini models; refuse the rest.

        From LiteLLM 1.112.0, LiteLLM's Gemini transform sends ``"priority"``
        and ``"flex"`` to Vertex as the ``X-Vertex-AI-LLM-Shared-Request-Type``
        request header and sends ``"default"`` as a request with no tier.
        Measured live on 2026-12-15 at LiteLLM 1.113.5 on
        ``gemini-3.1-flash-lite``: ``"priority"`` was served and reported as
        ``priority``; ``"default"`` was served on the standard lane and
        reported as ``default``; ``"flex"`` was served and reported as
        ``flex`` in location ``global`` and refused by Vertex with a 400
        (``Flex API is not supported for project: … or selected region.``) in
        ``us``, so whether flex is available depends on the location. The
        value is forwarded as written; LiteLLM lower-cases it for the header.

        Refused before sending, in this order:

        - Any model LiteLLM does not route through its Gemini transform
          (partner models such as Claude, Gemma, Model Garden and legacy ids),
          decided with LiteLLM's own ``get_vertex_ai_model_route``, and a
          tuned Gemini endpoint (``gemini/<endpoint id>``), which that
          transform does reach. LiteLLM refuses the argument for Claude; what
          happens to a tier on the other routes and on a tuned endpoint is
          unmeasured.
        - Every value under a LiteLLM older than 1.112.0, which sends the tier
          in the request body instead, in a form Vertex answered with a 400
          (``Invalid value at 'service_tier'``, measured 2026-11-17).
        - Any other value. LiteLLM drops ``"auto"`` and ``"unspecified"``
          without a word, accepts ``"standard"`` and ``"standard_only"`` and
          sends them with no tier (read from LiteLLM 1.113.5's source; a
          dropped and an honoured standard request look the same on the
          wire), and raises its own error for any other name.
        """
        from litellm.llms.vertex_ai.common_utils import (
            VertexAIModelRoute,
            get_vertex_ai_model_route,
        )

        if get_vertex_ai_model_route(model) != VertexAIModelRoute.GEMINI or _is_tuned_endpoint(
            model
        ):
            self.refuse_service_tier(
                tier,
                model,
                "LiteLLM sends a Vertex service tier only for Gemini models, and it is measured "
                + "only on Gemini base models; LiteLLM refuses the argument for partner models "
                + "such as Claude",
            )
        if not _litellm_sends_vertex_tier_header():
            self.refuse_service_tier(
                tier,
                model,
                "the installed LiteLLM sends the tier in the request body, which Vertex answered "
                + f"with a 400 when last measured (2026-11-17); upgrade LiteLLM to {_FIRST_HEADER_RELEASE_TEXT} or later",
            )
        if tier.lower() not in _VERTEX_FORWARDED_TIERS:
            self.refuse_service_tier(
                tier,
                model,
                'Vertex takes only "priority", "flex" and "default"; LiteLLM drops "auto" and '
                + '"unspecified" without a word, sends "standard" and "standard_only" with no '
                + "tier, and refuses any other name",
            )
        return {"service_tier": tier}

    @override
    @classmethod
    def build(cls, config: LLMClientConfig) -> VertexProvider:
        """Construct from an :class:`LLMClientConfig` (project/location only; no secrets)."""
        return cls(
            model=config.model,
            vertex_project=config.vertex_project,
            vertex_location=config.vertex_location,
            reasoning_effort=config.reasoning_effort,
            service_tier=config.service_tier,
            structured_output=config.gemini_structured_output,
        )
