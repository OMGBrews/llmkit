"""The log record itself: the data contract every sink consumes.

Depends on nothing but :mod:`llmkit._types`, which is what makes the package's
internal dependency direction obvious — record <- sink <- local_yaml <-
registry.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, NotRequired, TypedDict

from llmkit._types import ChatMessage, ReasoningEffort

# Compact append-only summary sibling to the per-call YAML files: one JSON
# line per call, so cross-call scans don't have to glob + parse every YAML.
INDEX_FILENAME = "index.jsonl"


class OutcomeErrorItem(TypedDict):
    """One validation error of a rejected structured-output round.

    The three fields pydantic reports for each error, as plain data: ``loc``
    is the field path as a list, ``msg`` the message (a custom validator's
    message verbatim) and ``type`` pydantic's error type. Pydantic's ``input``,
    ``ctx`` and ``url`` are left out, so the rejected answer is not copied. A
    value or key pydantic itself names is kept: a discriminated union's
    unmatched tag in ``msg``, a forbidden extra key or a ``dict`` key in
    ``loc``.
    """

    loc: list[str | int]
    msg: str
    type: str


class RequestOutcome(TypedDict):
    """How the schema check judged the answer one dispatch received.

    ``status`` is ``"accepted"`` when the answer passed schema validation and
    ``"rejected"`` when it failed and either prompted an in-call repair or
    exhausted the repair allowance. ``accepted`` says nothing about later
    checks: an ``on_result`` hook that rejects the parsed value shows in the
    record's ``error``. ``errors`` lists a rejection's validation errors, and
    is ``None`` for an accepted answer or a rejection that carried no pydantic
    errors.
    """

    status: Literal["accepted", "rejected"]
    errors: list[OutcomeErrorItem] | None


class RequestSnapshot(TypedDict):
    """One attempted llmkit dispatch, detached from transport working data.

    ``settings`` contains only allowlisted data prepared for LiteLLM, including
    ``parallel_tool_calls``, ``service_tier`` and ``speed`` when present. From
    ``extra_body`` and ``stream_options`` it keeps only the nested fields
    ``extra_body.provider.require_parameters``, ``extra_body.reasoning.effort``
    and ``stream_options.include_usage``. It never includes credentials, raw
    provider kwargs or a provider's non-numeric ``timeout`` object. History
    covers repairs and temperature reissues but excludes SDK-internal activity.

    ``outcome`` is the verdict on the answer this dispatch received, written
    on structured-output calls once the schema check has judged it (see
    :class:`RequestOutcome`). It is ``None`` or absent where no answer was
    judged: tool-lane, compose-lane and text entries, a send that failed or
    was filtered, the refused send of a temperature reissue, and a response
    with no choices. The key is optional so a four-key snapshot stays valid;
    the YAML sink writes it as ``null`` when absent.
    """

    messages: list[dict[str, object]]
    tools: list[dict[str, object]]
    repair: bool
    settings: dict[str, object]
    outcome: NotRequired[RequestOutcome | None]


@dataclass(frozen=True)
class LLMCallRecord:
    """One outer call attempt, as written to the log sink.

    ``model`` is the *resolved effective* model (the provider default
    substituted when the caller passed ``None``) and ``provider`` names
    the active provider's route — the provider's name (``"OpenAI"``), or the
    name with the endpoint's host in brackets (``"OpenAI (api.moonshot.ai)"``)
    for a provider built with an explicit ``base_url`` elsewhere; it is the
    key the call was rate limited under — so cost attribution is a ``grep``
    over the logs rather than a code trace. ``schema`` is the output schema name for a
    structured call; the literal ``"text"`` / ``"stream"`` for a buffered or
    streamed plain-text call; and ``"tools"`` / ``"tools-stream"`` for a
    buffered or streamed tool turn (``"tools+<Name>"`` when a compose schema
    was supplied), and ``"decision"`` for a decision call. Nothing branches on
    the value — it is a grep key. ``response`` is the Pydantic-dumped result,
    the accumulated text, the decision answers keyed by question name, or
    ``None``. A decision call's ``model`` is the decision default
    (``gemini-decision-1``) unless the caller passed one.

    ``prompt`` is the unchanged original caller input snapshotted at first
    execution, before cache and rate-limit waits. Every call family uses this
    meaning, including tool repair attempts. It is a string or a
    message sequence, with caller-supplied ``is_error`` flags preserved.

    ``requests`` is an ordered list of detached prepared requests in this
    outer attempt. Each entry has ``messages``, wire ``tools``, a ``repair``
    flag, allowlisted ``settings`` and, on structured-output calls, an
    ``outcome`` saying whether the schema check accepted or rejected that
    round's answer and why. Instructor repairs and temperature
    reissues each add an entry. An entry means llmkit attempted dispatch,
    including failed, cancelled or abandoned dispatches; it does not prove
    remote receipt or expose SDK-internal retries/transformations. Cache hits
    and attempts stopped before dispatch have an empty history. Use ``call_id``
    and ``attempt`` to join records. These containers are independently owned
    by the record, not deeply immutable; mutating them cannot affect retries.

    ``approximate_cost`` is a best-effort USD estimate for budget
    visibility — NOT a billing figure. It is sourced from LiteLLM's cost for
    each completion or its calculator over streamed token usage (no local
    price table), preferring a provider-reported cost. It covers every
    completion the attempt was charged for: one that ended truncated,
    filtered or provider-failed, and on the structured lane the sum over
    instructor's in-call repair sends. It is ``None`` when pricing is
    unavailable, including nonlocal zero-price table placeholders, or when no
    completion arrived (a transport failure before any response, an abandoned
    stream). A cache hit records ``0.0``: nothing was paid for it.

    ``call_id`` is one ``uuid4`` hex per *logical* call and ``attempt`` the
    1-based attempt number within it, so the N records a retried call
    produces join on ``call_id`` instead of feature + timestamp proximity
    (which breaks under concurrent same-feature fan-out). That holds whether
    llmkit retries the call itself or an outer
    :func:`~llmkit.retry.with_retries` re-runs it: each pass of that loop
    rejoins the logical call, so ``attempt`` keeps rising.

    ``queue_wait_ms`` measures this attempt's own wait for llmkit's rate
    limiter, even if the consumer makes other calls between chunks.
    ``duration_ms`` includes that wait and time between pulls. A completed
    tool stream stops its clock when the final result is assembled, before
    the consumer runs tools. Text streams and incomplete tool turns measure
    through exhaustion, close or failure.

    ``first_chunk_ms`` is, for a streamed attempt, the time from the
    attempt's start to the first wire frame of any kind the provider sent (a
    role-only, reasoning or usage frame counts, not just text). Like
    ``duration_ms`` it is measured from the attempt's start, so it includes
    ``queue_wait_ms``, and ``first_chunk_ms - queue_wait_ms`` is the
    provider's own time to first chunk. It is ``None`` on every buffered
    record, on a cache hit, and on a streamed attempt that received no frame,
    which is how a stream cut off before its first chunk reads.

    ``cache_hit`` is ``True`` when the response cache
    (:func:`~llmkit.configure_llm_cache`) supplied this pass's answer instead
    of a provider, and it is the field that disambiguates every other one on
    such a record: one record is still one pass of the call (``attempt``
    counts it), but no provider attempt was made, so ``approximate_cost`` is
    ``0.0``, ``usage`` and ``queue_wait_ms`` are ``None`` (no tokens spent, no
    rate-limiter slot taken — a ``None`` ``queue_wait_ms`` otherwise means an
    attempt failed before acquiring one), and ``duration_ms`` is the lookup
    plus any wait on an identical request in flight. A streamed hit also
    counts the time spent handling the replayed chunk. A hit has its own
    ``call_id``; ``source_call_id`` names the paid call whose stored answer it
    read (``None`` on every record that is not a hit). The YAML body carries
    both; ``index.jsonl`` carries ``cache_hit`` only. A stored answer the
    caller's ``on_result`` hook rejects is still such a pass: its record has
    ``cache_hit`` ``True``, ``response`` the rejected answer and ``error`` the
    hook's own exception (not the :class:`~llmkit.ResultValidationError` a
    validation-budget exception becomes), and the live attempt that follows
    is numbered after it, so a hit that was rejected reads as an error record
    with ``cache_hit`` ``True``. A single-flight follower that rejects the
    stored answer and then the in-flight leader's writes one such record for
    each.

    ``temperature`` is the temperature the request actually sent. It is
    ``None`` exactly when none was sent and the model's default sampling
    applied — an unset call (llmkit's :data:`~llmkit.DEFAULT_TEMPERATURE` is
    ``None``), an explicit ``temperature=None``, or a value the model refused
    as unsupported, which llmkit then omitted on a single re-issue. A cache
    hit sent nothing and records the requested value. Custom sinks that read ``record.temperature`` must
    handle the ``None`` state (the YAML sink writes it as ``null``).

    ``run_id`` is the *outer* scope ``call_id`` does not provide: the run —
    an eval sweep, a rehearsal, an incident replay — that this call belonged
    to, so a shared log directory can be filtered by run instead of by
    timestamp window (which breaks whenever two runs overlap). The call layer
    stamps it from :func:`~llmkit.run_scope.get_run_id`, which resolves an
    active :func:`~llmkit.run_scope.run_scope`, then a process-wide
    :func:`~llmkit.run_scope.set_run_id`, then ``LLMKIT_RUN_ID``.

    Buffered calls resolve this value at record construction. A stream
    retains the value resolved at the start of each attempt or replay,
    including ``None``, even if the scope or defaults change before close.

    ``response`` contains plain JSON data for structured output, including
    schema-backed roots with nested dictionaries, lists, and explicit nulls;
    text calls store text. Tool-compose records likewise dump the parsed model
    rather than rendering its Python representation.

    The remaining fields are the call's own identity and request shape:
    ``started_at`` (UTC, when the attempt began), ``feature`` / ``label`` (the
    caller-supplied telemetry pair that scopes the log filename and the
    ``index.jsonl`` grouping), ``error`` (``"<ExceptionType>: <message>"`` for a
    failed attempt, or the bare type name where the exception carries no
    message, ``None`` for a clean one), and
    ``max_tokens`` / ``reasoning_effort`` (the request-shaping knobs as resolved
    for this call, ``None`` when not sent).

    Cancellation reaching an attempt or replay records ``"CancelledError"``
    with any message. A consumer closing an incomplete stream between items
    records :data:`~llmkit.STREAM_ABANDONED_ERROR`, even if cancellation
    prompted the close. Closing after the final tool result is a clean
    completion. The provider ``timeout`` records
    ``"TimeoutError: no provider response within <n>s"``.

    Two fields carry the **tool lane** and are ``None`` on every other
    surface: ``tools`` is the tool list as offered to the provider (each entry
    the ``{"type": "function", "function": {...}}`` wire shape
    :meth:`~llmkit.ToolDefinition.to_litellm` produces) and ``tool_calls`` is
    the calls the model requested whose arguments parsed
    (:meth:`~llmkit.ToolCall.to_wire` shape); malformed ones are listed in
    ``response`` under ``invalid_calls``.

    ``usage`` carries token counts as delivered by LiteLLM on successful,
    truncated, filtered and native-failed completions, and on answers that
    failed validation. Alongside prompt, completion and total counts,
    ``cache_write_tokens`` and ``cached_read_tokens`` report aggregate provider
    prompt-cache activity. Each is ``None`` when absent from normalized usage;
    upstream synthesized zeros remain zero. These are not retention-duration
    breakdowns or a complete billing record. Transport failures may log ``None``.
    A cache hit spent no tokens and logs ``None``. Both stream lanes ask for
    usage and retain the counts on every stream that runs out.

    ``output_limit`` is truncation-only: the completion's finish reason and
    token counts (:meth:`~llmkit.OutputLimitDiagnostics.to_log_dict`). A
    truncation with no reported counts is a mapping of nulls, not ``None``.
    ``partial_text`` carries the unfinished, filtered or failed answer text,
    including a structured or compose answer that failed validation and a
    rejected tool round's raw arguments.
    Buffered attempts keep ``response=None``; streams keep the transcript
    already delivered to the consumer. Reasoning tokens may contribute to
    counts without appearing in the partial text.

    ``finish_reason`` is LiteLLM's mapped (normalized) finish reason of the
    attempt's last completion — ``"stop"``, ``"length"``, ``"tool_calls"``,
    ``"content_filter"`` and so on — wherever the transport delivered one:
    on a clean answer, a truncation, a filtered or provider-failed answer,
    and an answer that failed validation or a hook. It is ``None`` where no
    reason arrived: a degenerate response with no choices, an attempt that
    failed before a response, an abandoned stream, and a cache hit. A clean
    ``error`` beside an unexpected reason (``"tool_calls"`` on a text call)
    or a ``None`` one is how an answer the provider did not finish normally
    reads. ``native_finish_reason`` is the provider's reason where the
    transport delivered it; ``None`` does not prove the provider supplied no
    reason.
    The YAML body carries these diagnostics, tools and usage; ``index.jsonl``
    omits them to keep its compact scan shape.

    ``requested_service_tier`` is the call's resolved ``service_tier``
    setting (the call keyword, else :class:`~llmkit.LLMCallOptions`, else the
    provider's configured tier), as the host wrote it; ``None`` when no tier
    applies or the attempt failed before reaching the transport. It is what
    the host asked for, not the request llmkit built from it: the provider
    may translate it (Anthropic sends ``"default"`` as ``standard_only`` and
    ``"priority"`` as fast mode, ``speed: "fast"``, with no tier).
    ``served_service_tier`` is the tier reported as served on the attempt's
    last response, or on the last stream frame that reported one, as LiteLLM
    delivered it and unmapped by llmkit: the response's own ``service_tier``,
    its usage block's ``service_tier``, or Google's ``trafficType`` as
    LiteLLM keeps it. From LiteLLM 1.112.0 LiteLLM maps a Vertex
    ``trafficType`` to ``"default"``, ``"priority"`` or ``"flex"`` itself;
    below it the record carries the raw traffic type, such as
    ``"ON_DEMAND"``. When the request asked for Anthropic fast mode, the
    usage block's ``speed`` (``"fast"`` or ``"standard"``) comes first, so
    a fast-mode call records ``"priority"`` requested and ``"fast"`` served.
    ``None`` means no tier reached llmkit, never that the requested tier was
    served. Because the value is the provider's own word, the two compare
    only where the response answers in the request's vocabulary: Google's
    raw traffic type and Anthropic's ``fast`` never equal a requested tier
    name. A cache hit records the requested tier and a ``None`` served
    tier. Both fields are in the YAML body and the index line.

    ``transport`` says what answered the attempt: ``"fake"`` when an
    :mod:`llmkit.testing` fake transport was installed when the record was
    built, ``"provider"`` otherwise — so records written by a test run read
    differently from real provider calls in a shared log folder. Every call
    lane stamps it, cache hits included (a hit under a fake reads
    ``"fake"``); it is ``None`` only on a directly constructed record. It is
    in the YAML body and the index line.

    ``retry`` is the retry layer's disposition of a failed attempt, so one
    record says whether its logical call failed there. ``"retrying"`` means
    the call's own retry loop decided to try again (decided before the backoff
    wait: a ``"retrying"`` attempt with no later attempt is a call cut off
    while waiting). Every other value ends the logical call and names why:
    ``"final:attempts_exhausted"`` (``max_attempts`` spent),
    ``"final:validation_exhausted"`` (the validation allowance spent),
    ``"final:not_retryable"`` (an error neither retry class covers; a
    retryable error under ``retry=NO_RETRY`` reads
    ``"final:attempts_exhausted"``, its one attempt spent),
    ``"final:output_streamed"`` (a stream had already yielded output, so it
    could not be replayed) and ``"final:cancelled"`` (a cancellation, an
    interrupt, or an abandoned stream). A cache hit rejected by ``on_result``
    reads ``"retrying"``: the call goes on to another try. ``retry`` is
    ``None`` on a successful attempt, and on a failed attempt whose deciding
    loop is not the call's own: a host's :func:`~llmkit.retry.with_retries`
    or :func:`~llmkit.retry.with_retries_stream` (``retry=NO_RETRY`` inside
    a host loop, or a double wrap), or the loop of another llmkit call whose
    ``on_result`` hook made this call. llmkit cannot know what that loop does
    with the error, so there the call failed only if its highest ``attempt``
    ended in error. It is in the YAML body,
    the index line and, when not ``None``, header line 2 as ``retry=<value>``.
    """

    started_at: datetime
    feature: str
    label: str | None
    model: str | None
    provider: str | None
    temperature: float | None
    duration_ms: float
    schema: str
    prompt: str | Sequence[ChatMessage]
    response: Any  # pyright: ignore[reportExplicitAny]  # raw-llm — Pydantic dump or accumulated text
    error: str | None
    approximate_cost: float | None = None
    max_tokens: int | None = None
    reasoning_effort: ReasoningEffort | None = None
    call_id: str | None = None
    attempt: int | None = None
    queue_wait_ms: float | None = None
    run_id: str | None = None
    tools: list[dict[str, object]] | None = None
    tool_calls: list[dict[str, object]] | None = None
    usage: dict[str, int | None] | None = None
    output_limit: dict[str, int | str | None] | None = None
    partial_text: str | None = None
    cache_hit: bool = False
    source_call_id: str | None = None
    first_chunk_ms: float | None = None
    native_finish_reason: str | None = None
    requested_service_tier: str | None = None
    served_service_tier: str | None = None
    requests: list[RequestSnapshot] = field(default_factory=list)
    transport: str | None = None
    finish_reason: str | None = None
    questions: list[dict[str, object]] | None = None
    retry: str | None = None
