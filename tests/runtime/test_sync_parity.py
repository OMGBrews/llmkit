"""The sync forms are the async calls, run synchronously.

PRINCIPLES.md promises that the sync form of a call carries every promise the
async form does. Two properties keep that true, and this module pins both:

* **Same signature.** Every ``*_sync`` function in :mod:`llmkit.calls` takes
  exactly the parameters of its async twin (names, kinds, defaults,
  annotations, type parameters, overloads) and returns what the async form's
  coroutine returns, or, for a stream, a ``Generator`` of what the async
  generator yields. A keyword added to one side and not the other fails here.
* **Same path.** Each sync form drives the async coroutine on llmkit's
  persistent loop, so retries, per-attempt logging, record capture and the
  retry progress callback behave identically. The loop identity check is what
  makes the test fail under a broken bridge: a wrapper that ran the coroutine
  under :func:`asyncio.run` would still retry and still capture (the fake is
  process-wide and the context carries the capture list), so only the loop it
  ran on would differ. :func:`test_a_bridge_that_bypasses_the_persistent_loop_fails`
  demonstrates that for the buffered bridge and
  :func:`test_a_stream_bridge_that_bypasses_the_persistent_loop_fails` for the
  stream bridge.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import typing
from collections.abc import AsyncGenerator, Callable, Coroutine, Generator, Iterator
from typing import TypeVar, cast

import pytest

from llmkit import (
    PredicateAnswer,
    PredicateQuestion,
    calls,
    capture_llm_records,
    retry_progress_callback,
)
from llmkit.providers import GoogleProvider
from llmkit.retry import RetryPolicy
from llmkit.sync import run_sync
from llmkit.testing import (
    DecisionReply,
    DecisionRequest,
    FakeToolCall,
    Reply,
    TransportRequest,
    install,
    rate_limit_error,
)
from llmkit.tools import ToolDefinition
from tests._support import OkSchema, ollama_call_defaults


@pytest.fixture(autouse=True)
def _ollama_and_defaults() -> Iterator[None]:
    """A keyless Ollama config, no cache, muted logging, default limits."""
    with ollama_call_defaults():
        yield


_NO_BACKOFF = RetryPolicy(backoff_base_seconds=0.0)
_TOOLS = [ToolDefinition("lookup", "Look a thing up.", {"type": "object"})]


_Fn = Callable[..., object]


def _fn(name: str) -> _Fn:
    return cast("_Fn", getattr(calls, name))


def _call_functions() -> dict[str, _Fn]:
    return {
        name: _fn(name)
        for name in calls.__all__
        if name.endswith("_llm_call") or "_llm_call_" in name
    }


def _sync_pairs() -> list[tuple[str, str]]:
    names = _call_functions()
    return sorted((name.removesuffix("_sync"), name) for name in names if name.endswith("_sync"))


def _is_async(fn: _Fn) -> bool:
    return inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn)


def test_every_async_call_has_a_sync_form() -> None:
    names = _call_functions()
    async_names = {name for name, fn in names.items() if _is_async(fn)}
    paired = {base for base, _ in _sync_pairs()}
    assert paired <= async_names, "a *_sync function has no async twin"
    assert async_names == paired, "an async call function has no *_sync form"
    assert {"text_llm_call_stream", "tool_llm_call_stream", "decision_llm_call"} <= paired


def _shape(fn: _Fn, *, as_sync: bool = False) -> tuple[object, ...]:
    """A comparable rendering of *fn*'s signature, return type included.

    Annotations are compared as source strings (``from __future__ import
    annotations`` keeps them unevaluated in the call modules), and type
    parameters by name and bound, since each function owns its own ``T``.

    With *as_sync*, an async generator function's return annotation
    ``AsyncGenerator[X]`` is rendered as the ``Generator[X]`` its sync form
    must declare; every other annotation is left as written.
    """
    sig = inspect.signature(fn)
    params = tuple(
        (p.name, p.kind, repr(cast("object", p.default)), str(cast("object", p.annotation)))
        for p in sig.parameters.values()
    )
    declared = cast("tuple[TypeVar, ...]", getattr(fn, "__type_params__", ()))
    type_params = tuple((tp.__name__, str(tp.__bound__)) for tp in declared)
    returns = str(cast("object", sig.return_annotation))
    if as_sync and inspect.isasyncgenfunction(fn):
        prefix = "AsyncGenerator["
        assert returns.startswith(prefix), f"{fn.__name__} does not return AsyncGenerator[...]"
        returns = "Generator[" + returns.removeprefix(prefix)
    return params, returns, type_params


@pytest.mark.parametrize(("async_name", "sync_name"), _sync_pairs())
def test_sync_signature_matches_async(async_name: str, sync_name: str) -> None:
    async_fn = _fn(async_name)
    sync_fn = _fn(sync_name)
    assert _is_async(async_fn)
    assert not _is_async(sync_fn)
    assert _shape(sync_fn) == _shape(async_fn, as_sync=True)
    async_overloads = typing.get_overloads(async_fn)
    sync_overloads = typing.get_overloads(sync_fn)
    assert len(sync_overloads) == len(async_overloads)
    for sync_overload, async_overload in zip(sync_overloads, async_overloads, strict=True):
        assert _shape(sync_overload) == _shape(async_overload, as_sync=True)


def test_the_parity_check_sees_a_divergent_keyword() -> None:
    """The comparison is not vacuous: one changed default is a mismatch."""

    async def base(prompt: str, *, label: str | None = None) -> str:
        return f"{prompt}{label}"

    def drifted(prompt: str, *, label: str | None = "x") -> str:
        return f"{prompt}{label}"

    assert _shape(drifted) != _shape(base, as_sync=True)


def test_the_parity_check_maps_only_to_generator() -> None:
    """A sync stream must declare ``Generator[X]``; ``Iterator[X]`` is a mismatch."""

    async def base(prompt: str) -> AsyncGenerator[str]:
        yield prompt

    def faithful(prompt: str) -> Generator[str]:
        yield prompt

    def loose(prompt: str) -> Iterator[str]:
        yield prompt

    assert _shape(faithful) == _shape(base, as_sync=True)
    assert _shape(loose) != _shape(base, as_sync=True)


# --- Same path -------------------------------------------------------------------

_Lane = Callable[[], object]


def _structured() -> object:
    return calls.structured_llm_call_sync("hi", OkSchema, feature="parity", retry=_NO_BACKOFF)


def _text() -> object:
    return calls.text_llm_call_sync("hi", feature="parity", retry=_NO_BACKOFF)


def _tool() -> object:
    return calls.tool_llm_call_sync("hi", _TOOLS, feature="parity", retry=_NO_BACKOFF)


def _text_stream() -> object:
    # Consumed fully, so the stream's record is written before the lane returns.
    return list(calls.text_llm_call_stream_sync("hi", feature="parity", retry=_NO_BACKOFF))


def _tool_stream() -> object:
    return list(calls.tool_llm_call_stream_sync("hi", _TOOLS, feature="parity", retry=_NO_BACKOFF))


# A decision call runs on Google AI Studio only; a per-call provider needs no
# registration, and its placeholder key never leaves the process.
_GOOGLE = GoogleProvider(api_key="k")
_QUESTIONS = {"ok": PredicateQuestion("Is it ok?")}


def _decision() -> object:
    return calls.decision_llm_call_sync(
        "hi", _QUESTIONS, feature="parity", provider=_GOOGLE, retry=_NO_BACKOFF
    )


_LANES: dict[str, _Lane] = {
    "structured": _structured,
    "text": _text,
    "tool": _tool,
    "text_stream": _text_stream,
    "tool_stream": _tool_stream,
    "decision": _decision,
}


def _answer(request: TransportRequest) -> Reply:
    if request.kind == "structured":
        return Reply.json(OkSchema(ok=True))
    if request.kind in ("tool", "tool_stream"):
        return Reply(tool_calls=[FakeToolCall("lookup", {})])
    return Reply.text("hello")


def _decide_answer(request: DecisionRequest) -> DecisionReply:
    del request
    return DecisionReply({"ok": PredicateAnswer(probability=0.9)})


async def _loop_id() -> int:
    return id(asyncio.get_running_loop())


def _check_sync_lane_drives_async_path(lane: _Lane) -> None:
    loops: list[int] = []
    progress: list[int] = []

    def fake(request: TransportRequest) -> Reply:
        loops.append(id(asyncio.get_running_loop()))
        if request.attempt == 1:
            raise rate_limit_error()
        return _answer(request)

    def decide(request: DecisionRequest) -> DecisionReply:
        loops.append(id(asyncio.get_running_loop()))
        if request.attempt == 1:
            raise rate_limit_error()
        return _decide_answer(request)

    def on_progress(*, label: str, attempt: int, max_attempts: int, error: BaseException) -> None:
        del label, max_attempts, error
        progress.append(attempt)

    with install(fake, decide=decide) as transport:
        with capture_llm_records() as records, retry_progress_callback(on_progress):
            result = lane()

    assert result, "the lane produced nothing"
    attempts = [r.attempt for r in transport.requests] + [
        r.attempt for r in transport.decision_requests
    ]
    assert attempts == [1, 2], "the retry did not run"
    assert [r.attempt for r in records] == [1, 2], "each attempt is captured"
    assert records[0].error is not None and records[1].error is None
    assert progress == [1], "the retry progress callback crossed the bridge"
    persistent = run_sync(_loop_id())
    assert loops == [persistent, persistent], "the call did not run on the persistent loop"


@pytest.mark.parametrize("lane", sorted(_LANES))
def test_sync_form_drives_the_async_path(lane: str) -> None:
    _check_sync_lane_drives_async_path(_LANES[lane])


def test_sync_form_from_a_foreign_loop_uses_the_persistent_loop() -> None:
    """A sync form called inside another running loop still takes the same path."""

    async def host() -> None:
        _check_sync_lane_drives_async_path(_text)

    asyncio.run(host())


def test_a_bridge_that_bypasses_the_persistent_loop_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The targeted break: a wrapper that runs its coroutine under ``asyncio.run``."""

    def fresh_loop(coro: Coroutine[object, object, object], **_: object) -> object:
        return asyncio.run(coro)

    import llmkit.calls.text as text_module

    monkeypatch.setattr(text_module, "run_sync", fresh_loop)
    with pytest.raises(AssertionError, match="persistent loop"):
        _check_sync_lane_drives_async_path(_text)


def test_a_decision_bridge_that_bypasses_the_persistent_loop_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same break in the decision module: its lane sees it too."""

    def fresh_loop(coro: Coroutine[object, object, object], **_: object) -> object:
        return asyncio.run(coro)

    import llmkit.calls.decision as decision_module

    monkeypatch.setattr(decision_module, "run_sync", fresh_loop)
    with pytest.raises(AssertionError, match="persistent loop"):
        _check_sync_lane_drives_async_path(_decision)


def test_a_stream_bridge_that_bypasses_the_persistent_loop_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The targeted break for streams: a bridge that drains the stream on a fresh loop."""

    def fresh_loop(agen: AsyncGenerator[object]) -> Iterator[object]:
        async def drain() -> list[object]:
            return [item async for item in agen]

        return iter(asyncio.run(drain()))

    import llmkit.calls.stream as stream_module

    monkeypatch.setattr(stream_module, "iterate_sync", fresh_loop)
    with pytest.raises(AssertionError, match="persistent loop"):
        _check_sync_lane_drives_async_path(_text_stream)


# --- No added ceiling ------------------------------------------------------------


@pytest.mark.parametrize("lane", sorted(_LANES))
def test_sync_form_adds_no_whole_call_ceiling(lane: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A sync call may outlast ``run_sync``'s default wait, as the async call may.

    The default is shrunk below the fake's reply delay: the wrapper still
    returns, while a direct ``run_sync`` of the same length times out.
    """
    import llmkit.sync as sync_module

    monkeypatch.setattr(sync_module, "_DEFAULT_TIMEOUT_SECONDS", 0.05)

    def slow(request: TransportRequest) -> Reply:
        answer = _answer(request)
        return Reply(
            content=answer.content,
            tool_calls=answer.tool_calls,
            delay=0.3,
        )

    def slow_decide(request: DecisionRequest) -> DecisionReply:
        return dataclasses.replace(_decide_answer(request), delay=0.3)

    with install(slow, decide=slow_decide):
        assert _LANES[lane]() is not None

    with pytest.raises(TimeoutError):
        run_sync(asyncio.sleep(0.3))
