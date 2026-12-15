"""Import-time laziness of litellm.

``import llmkit`` must not import litellm: the multi-second litellm import is
deferred to the first provider call (``llmkit._litellm``). The transport
classification in :mod:`llmkit.exceptions` participates via a lazy stand-in
for ``litellm.exceptions.ServiceUnavailableError`` that resolves the real
class only once litellm is genuinely loaded. These tests run fresh
interpreters so the parent test session's own litellm import can't mask a
regression.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap


def _run_python(code: str) -> None:
    """Run *code* in a fresh interpreter, failing the test on a non-zero exit."""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_import_llmkit_does_not_import_litellm() -> None:
    """``import llmkit`` leaves litellm out of ``sys.modules``.

    Regression test: a module-level ``import litellm`` in
    ``llmkit.exceptions`` (added for the 503 transport entry) made every
    ``import llmkit`` pay the full multi-second litellm import, roughly
    doubling import time for a local-first library consumed by CLIs.
    """
    _run_python("import llmkit, sys; assert 'litellm' not in sys.modules")


def test_import_llmkit_testing_does_not_import_litellm() -> None:
    """``import llmkit.testing`` leaves litellm out of ``sys.modules`` too.

    The public testing transport and its failure helpers build the exceptions
    the transport tuple names without the litellm import a provider call pays.
    """
    _run_python(
        textwrap.dedent(
            """
            import sys
            import llmkit.testing
            llmkit.testing.rate_limit_error(1)
            llmkit.testing.service_unavailable_error()
            assert 'litellm' not in sys.modules
            """
        )
    )


def test_transport_classification_works_without_litellm_loaded() -> None:
    """The lazy 503 entry is inert before litellm loads.

    Classifying against ``LLM_TRANSPORT_ERRORS`` neither imports litellm nor
    crashes: a litellm exception instance can't exist until litellm is in
    ``sys.modules``, so the stand-in simply matches nothing yet.
    """
    _run_python(
        textwrap.dedent(
            """
            import sys
            import llmkit
            assert isinstance(TimeoutError(), llmkit.LLM_TRANSPORT_ERRORS)
            assert not isinstance(ValueError(), llmkit.LLM_TRANSPORT_ERRORS)
            assert 'litellm' not in sys.modules
            """
        )
    )


def test_owned_503_is_except_catchable_without_litellm_loaded() -> None:
    """llmkit's own ``ServiceUnavailableError`` — the class the transport
    boundary re-raises litellm 503s as — is a plain, statically-listed tuple
    member: a literal ``except`` clause over the documented catch-set matches
    it with litellm never imported. This is the property the lazy stand-in
    alone could not provide (``except`` matching bypasses metaclass hooks).
    """
    _run_python(
        textwrap.dedent(
            """
            import sys
            import llmkit
            try:
                raise llmkit.ServiceUnavailableError(
                    'down', provider='openai', model='gpt-4o-mini', response=None
                )
            except llmkit.LLM_RECOVERABLE_ERRORS:
                pass
            assert 'litellm' not in sys.modules
            """
        )
    )


def test_litellm_503_classifies_as_transport_once_litellm_imported() -> None:
    """Once litellm IS loaded, its real 503 still classifies as transport.

    The stand-in resolves ``litellm.exceptions.ServiceUnavailableError`` at
    ``isinstance`` time, so a genuine litellm 503 raised after the (lazy)
    litellm import matches ``LLM_TRANSPORT_ERRORS`` exactly as the previous
    eager listing did.
    """
    _run_python(
        textwrap.dedent(
            """
            import sys
            import llmkit
            assert 'litellm' not in sys.modules
            import litellm
            err = litellm.exceptions.ServiceUnavailableError(
                message='service unavailable', llm_provider='openai', model='gpt-4o-mini'
            )
            assert isinstance(err, llmkit.LLM_TRANSPORT_ERRORS)
            assert isinstance(err, llmkit.LLM_RECOVERABLE_ERRORS)
            """
        )
    )


# The child script for the per-call member ordering test. The spy stands in for
# the ``make_provider`` that ``coerce_call_provider`` calls, records whether
# LiteLLM (whose import loads ``.env``) is already imported, then stops the call.
_MEMBER_ORDERING_CHILD = """
import sys
import llmkit
import llmkit.providers as providers
from llmkit import Provider, text_llm_call_sync

seen = []

class Stop(Exception):
    pass

def spy(member, **_kwargs):
    seen.append("litellm" in sys.modules)
    raise Stop

providers.make_provider = spy
assert "litellm" not in sys.modules
try:
    text_llm_call_sync("hi", feature="x", provider=Provider.OLLAMA)
except Stop:
    pass
else:
    raise AssertionError("the spy was not reached")
assert seen == [True], seen
"""


def test_a_per_call_member_imports_litellm_before_it_is_built() -> None:
    """A member passed as ``provider=`` is built after LiteLLM's import.

    That import runs ``load_dotenv()``, so building first would miss a key kept
    only in a ``.env`` file on the first call of a process and find it on the
    second. A fresh interpreter, because this test session imported LiteLLM
    long ago.
    """
    _run_python(_MEMBER_ORDERING_CHILD)


def test_a_refused_provider_string_leaves_litellm_unimported() -> None:
    """The bare-string refusal happens before anything imports LiteLLM."""
    _run_python(
        textwrap.dedent(
            """
            import sys
            from llmkit import text_llm_call_sync
            try:
                text_llm_call_sync("hi", feature="x", provider="openai")
            except TypeError:
                pass
            else:
                raise AssertionError("the string was accepted")
            assert 'litellm' not in sys.modules
            """
        )
    )


def test_an_unconfigured_call_leaves_litellm_unimported() -> None:
    """The not-configured error, too, comes before LiteLLM's import."""
    _run_python(
        textwrap.dedent(
            """
            import sys
            from llmkit import LLMClientNotConfiguredError, text_llm_call_sync
            try:
                text_llm_call_sync("hi", feature="x")
            except LLMClientNotConfiguredError:
                pass
            else:
                raise AssertionError("the call ran unconfigured")
            assert 'litellm' not in sys.modules
            """
        )
    )


def test_transient_normalization_and_catching_stay_litellm_free() -> None:
    _run_python(
        textwrap.dedent(
            """
            import sys
            import httpx
            import openai
            import llmkit
            from llmkit.exceptions import normalize_transient_provider_error
            original = openai.APIStatusError(
                'temporary', body=None,
                response=httpx.Response(502, request=httpx.Request('POST', 'https://offline.invalid'))
            )
            normalized = normalize_transient_provider_error(original)
            assert isinstance(normalized, llmkit.TransientProviderError)
            try:
                raise normalized from original
            except llmkit.LLM_RECOVERABLE_ERRORS as caught:
                assert caught.__cause__ is original
            assert 'litellm' not in sys.modules
            """
        )
    )


def test_the_decision_surface_stays_litellm_free_until_a_request() -> None:
    """The decision types and the decision call's refusals import no LiteLLM.

    The question and answer types are llmkit's own rather than LiteLLM's
    re-exports so that importing them stays cheap, and a route refused before
    any request (here a per-call Ollama instance) never reaches the transport.
    """
    _run_python(
        textwrap.dedent(
            """
            import sys
            import llmkit
            import llmkit.calls.decision
            import llmkit.decisions
            from llmkit import (
                ChoiceQuestion,
                DecisionRouteUnsupportedError,
                PredicateAnswer,
                PredicateQuestion,
                ScoreQuestion,
                decision_llm_call_sync,
            )
            from llmkit.providers import OllamaProvider
            from llmkit.testing import REFUSED, DecisionReply
            questions = {
                "spam": PredicateQuestion("Is it spam?"),
                "tone": ChoiceQuestion("Which tone?", ["calm", "angry"]),
                "risk": ScoreQuestion("How risky?", ["low", "high"]),
            }
            _ = DecisionReply({"spam": PredicateAnswer(0.5), "tone": REFUSED})
            try:
                decision_llm_call_sync(
                    "x", questions, feature="x", provider=OllamaProvider(model="m")
                )
            except DecisionRouteUnsupportedError:
                pass
            else:
                raise AssertionError("the Ollama route was accepted")
            assert 'litellm' not in sys.modules
            """
        )
    )
