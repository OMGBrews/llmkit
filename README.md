# llmkit

A thin, opinionated, **local-first** layer over [LiteLLM](https://github.com/BerriAI/litellm) (with [instructor](https://github.com/567-labs/instructor) for structured output). It gives an application one provider-agnostic call surface across **OpenRouter, Google AI Studio, Gemini Enterprise Agent Platform (formerly Vertex AI), Anthropic, OpenAI, DeepSeek, Cerebras, Moonshot (Kimi), Alibaba (Qwen, via QwenCloud), AWS Bedrock, and local Ollama**, with validated structured output, per-provider rate limiting (concurrency on by default; optional requests-/tokens-per-minute), **agent-readable per-call logging**, and **transient-error retries on by default** — all out of the box — plus an opt-in, host-pluggable response cache. One call is not a chat completion: a [decision call](#decision-calls) asks closed questions about a text and returns each answer's probabilities, on Google AI Studio only.

LiteLLM is the implementation of the HTTP providers; llmkit owns the ergonomic call surface, the structured-output mode pinning, the rate-limit policy, and the logging convention. It is **not** a gateway and does not reimplement transport — that is solved, and reimplementing it is the thing this library deliberately does not do.

## Contents

- [Why llmkit](#why-llmkit)
- [Install](#install)
- [Quick start](#quick-start)
- [Call reference](#call-reference)
  - [Input ownership](#input-ownership)
  - [When a structured answer fails validation](#when-a-structured-answer-fails-validation)
  - [When a text answer is cut off](#when-a-text-answer-is-cut-off)
  - [Tool calls with a structured final answer](#tool-calls-with-a-structured-final-answer)
  - [Choosing which tool the model calls](#choosing-which-tool-the-model-calls)
  - [Streaming a tool turn](#streaming-a-tool-turn)
  - [When a call doesn't parse](#when-a-call-doesnt-parse)
  - [Telling the model a tool failed](#telling-the-model-a-tool-failed)
  - [Tool schemas: hand them over unprocessed](#tool-schemas-hand-them-over-unprocessed)
  - [Reusing call options](#reusing-call-options)
  - [Per-request timeout](#per-request-timeout)
  - [Contracts as JSON-schema dicts](#contracts-as-json-schema-dicts)
  - [Decision calls](#decision-calls)
- [Rate limiting](#rate-limiting)
  - [Adaptive concurrency](#adaptive-concurrency)
  - [Observing backpressure](#observing-backpressure)
  - [Circuit breaker](#circuit-breaker)
  - [Joining the global rate limit directly](#joining-the-global-rate-limit-directly)
- [Logging: agent-readable by default](#logging-agent-readable-by-default)
  - [Grouping calls by run](#grouping-calls-by-run)
  - [Where the logs go](#where-the-logs-go)
  - [Environment switches](#environment-switches)
  - [Retention: bounded by default](#retention-bounded-by-default)
  - [Capturing call records](#capturing-call-records)
  - [Redacting records: `transform`](#redacting-records-transform)
  - [Write your own `LogSink`](#write-your-own-logsink)
- [Response cache](#response-cache)
  - [What counts as the same request](#what-counts-as-the-same-request)
  - [What a hit looks like in the log](#what-a-hit-looks-like-in-the-log)
  - [Write your own store](#write-your-own-store)
- [Configuration](#configuration)
  - [`BEDROCK` and `VERTEX` do not own their endpoints](#bedrock-and-vertex-do-not-own-their-endpoints)
  - [Service tier](#service-tier)
  - [Switching provider for a whole program](#switching-provider-for-a-whole-program)
  - [Switching provider per call](#switching-provider-per-call)
  - [OpenRouter: schema-honoring routing](#openrouter-schema-honoring-routing)
- [Retries](#retries)
  - [Automatic retries, on by default](#automatic-retries-on-by-default)
  - [Backoff and `Retry-After`](#backoff-and-retry-after)
  - [Tuning or opting out per call](#tuning-or-opting-out-per-call)
  - [Wrapping your own work: `with_retries()`](#wrapping-your-own-work-with_retries)
  - [instructor's in-call schema repair](#instructors-in-call-schema-repair)
  - [Re-rolling on a semantically-bad result](#re-rolling-on-a-semantically-bad-result)
- [Testing your app with a fake transport](#testing-your-app-with-a-fake-transport)
  - [Faking a decision call](#faking-a-decision-call)
  - [Simulating failures](#simulating-failures)
  - [What the fake does not see](#what-the-fake-does-not-see)
- [Development](#development)
- [Status & support](#status--support)
- [License](#license)

## Why llmkit

- **Structured output that actually validates.** Each provider is pinned to an explicit, live-measured structured-output mode (never instructor's auto-`Mode.TOOLS`, which silently regresses Gemini to empty shapes), and instructor's in-call validation-retry repairs malformed JSON. You pass a Pydantic model; you get a validated instance back. (Truncations, content filters and provider-reported failures receive their own errors before parsing; see [Retries](#retries).)
- **Switching providers and models is easy.** OpenRouter / Google AI Studio / Google's Agent Platform / Anthropic / OpenAI / DeepSeek / Cerebras / Moonshot / Alibaba / AWS Bedrock / Ollama behind one `Provider` enum and one `LLMClientConfig`. Switching the provider for a whole program is a config edit, and switching it for one call is one argument on that call, the same as switching the model, so comparing vendors in one program is an ordinary use. Call sites that do not care which vendor answers never name one. The same Gemini models are reachable two ways — AI Studio (a bearer key) or Google's Agent Platform (Google Cloud, with a `vertex_location` data-residency control) — just like Claude is reachable direct or via Bedrock.
- **Logging tuned for coding agents.** Every call is logged verdict-first (see [Logging](#logging-agent-readable-by-default)) — the design assumption is that the reader is usually an LLM coding agent debugging a run, not a dashboard.
- **Local-first, zero infra.** The default sink writes plain files to a directory. No collector, no account, no network. A pluggable `LogSink` lets you ship records anywhere later without touching call sites.

These four are the headline; [`PRINCIPLES.md`](PRINCIPLES.md) states the full set of design principles behind the library.

## Install

This README describes `main`, which may include unreleased changes. After
installing, check `llmkit.__version__` and read the README at the matching
`v<version>` tag in this repository. The [changelog](CHANGELOG.md) distinguishes
released changes from `[Unreleased]`.

```bash
uv add omg-llmkit          # or: pip install omg-llmkit
```

The distribution is published as **`omg-llmkit`** (the bare `llmkit` name was already
taken on PyPI), but the import name is just `llmkit`:

```python
import llmkit
```

You **install** `omg-llmkit` but **import** `llmkit` — that split trips a natural
post-install smoke test. A mistaken `import omg_llmkit` (the install name) raises
a clear one-line redirect to `import llmkit`, not a bare
`ModuleNotFoundError` that leaves you guessing.

`llmkit.__version__` reports the installed version. It is read from the
`omg-llmkit` distribution's metadata rather than hardcoded, so it cannot drift
from what you installed; a source tree with no installed metadata reports
`"0.0.0+unknown"` instead of raising at import.

Requires Python ≥ 3.12.

The supported OpenAI SDK range is `>=2.20.0,<3`;
SDK 3 uses `httpx2` and is not yet supported by llmkit's error handling.

The core install routes OpenRouter, Google AI Studio, Anthropic, OpenAI,
DeepSeek, Cerebras, Moonshot, Alibaba, and Ollama with no extra dependencies. Two providers gate their
dependencies behind opt-in extras so hosts pay only for what they call:

```bash
pip install "omg-llmkit[bedrock]"    # Claude-on-Bedrock (boto3 for SigV4 signing)
pip install "omg-llmkit[vertex]"     # Gemini via Google's Agent Platform
pip install "omg-llmkit[all]"        # both of the above
```

Bedrock's `[bedrock]` extra pulls only `boto3` (LiteLLM signs Bedrock requests
with AWS SigV4 through it), and constructing the `BedrockProvider` without it
raises a clear `install omg-llmkit[bedrock]` error at construction, not a
cryptic failure on the first call. Google's Agent Platform is the same shape: its `[vertex]`
extra pulls only `google-auth` (LiteLLM mints Google's Agent Platform OAuth token through
it), and constructing the `VertexProvider` without it raises a clear `install
omg-llmkit[vertex]` error — a host using another provider takes on no Google dependency.
Direct Anthropic routing needs no SDK at all: LiteLLM speaks the Anthropic
HTTP API itself, so there is no `[anthropic]` extra.

## Quick start

```python
from pydantic import BaseModel
from llmkit import (
    LLMClientConfig,
    Provider,
    configure_llm_client,
    structured_llm_call,
    structured_llm_call_sync,
)

# Point the library at a provider once, at startup. The key comes from
# OPENROUTER_API_KEY, and with no model set OpenRouter's default model answers.
configure_llm_client(LLMClientConfig(provider=Provider.OPENROUTER))

class Summary(BaseModel):
    title: str
    bullets: list[str]

# From synchronous code:
result: Summary = structured_llm_call_sync(
    prompt="Summarize the attached report.",
    output_schema=Summary,
    feature="reports",      # groups calls in the logs
    label="exec_summary",   # names this specific call in the logs
)

# From async code, the same call awaited:
async def summarize() -> Summary:
    return await structured_llm_call(
        prompt="Summarize the attached report.",
        output_schema=Summary,
        feature="reports",
        label="exec_summary",
    )
```

The two forms are the same call. They take the same arguments and give the
same retries, logging and result; the sync form runs the async call on
llmkit's own event loop and waits for it. Inside async code, await the async
form. A `KeyboardInterrupt` or `SystemExit` raised inside a sync call or a
sync stream step, such as a hook or tool calling `sys.exit()`, is raised to
the sync caller, and the loop keeps running for later sync calls.

Every call is logged with nothing to set up: one YAML file per attempt lands in
`data/llm-logs/` under the nearest directory holding a `pyproject.toml` or
`.git`, and files are kept for 30 days. The records hold your prompts and the
answers in full; see [Logging](#logging-agent-readable-by-default) for what
they contain. To turn logging off, call `configure_llm_logging(None)` at
startup, or set `LLMKIT_LOG=off` in the environment. llmkit announces the
directory once, at the first write, but as an INFO line on the `llmkit.logging`
logger, so you see it only if your program configures Python logging to show
INFO. To find the records without that, `llmkit.default_log_dir()` tells you
where a run started from the current directory will write, and
`llmkit.get_log_sink().log_dir` is the directory the running sink uses. If
the project folder cannot hold files, the sink writes to a per-user directory
instead and says so in a WARNING. See [Where the logs go](#where-the-logs-go).

> **Two defaults worth knowing up front.**
> - **llmkit sends no `temperature` unless you set one.** A call that sets none anywhere hands LiteLLM **no `temperature` field at all**, so the provider's own default sampling applies; pass a number (e.g. `temperature=0.0`) to choose one, and it is forwarded. Some models take no temperature (GPT-5 models with reasoning active, Claude 5.5-era models, and Google's upcoming Gemini models): when LiteLLM or the provider refuses yours as unsupported, llmkit re-issues the request once without it, logs a warning the first time each model refuses, and the call record shows `temperature: null`, so no host needs LiteLLM's global `drop_params`. LiteLLM itself still adds a temperature on Gemini 3 routes — see [Provider-default sampling](#provider-default-sampling-temperaturenone).
> - **Any call switches provider with one argument, as it switches model.** `provider=Provider.ANTHROPIC` sends that call to Anthropic and leaves the registration above alone, so one program can compare several vendors on the same prompt. See [Switching provider per call](#switching-provider-per-call).

Switching this whole program to Ollama, or to a provider whose key is already
in its own environment variable, is one field: change `provider=`. The new
provider reads its own credentials and answers with its own default model, both
listed under [configuration](#configuration). Bedrock and Google's Agent
Platform also need their extra and a region or location; see
[Switching provider for a whole program](#switching-provider-for-a-whole-program).
For local calls, first start an Ollama server and pull the model as described in
[Contributing: live provider tests](CONTRIBUTING.md#live-provider-tests). Then
change the registration above to:

```python
configure_llm_client(LLMClientConfig(provider=Provider.OLLAMA))  # llama3.2 on localhost:11434
```

Pinning `model` makes a switch two fields, because model ids are spelled per
route; see [Switching provider for a whole program](#switching-provider-for-a-whole-program).

For the next step, see [call reference](#call-reference) for tools, streaming,
and shared options; [configuration](#configuration) for provider defaults;
and [logging](#logging-agent-readable-by-default) for stored data and retention.

## Call reference

The public call surface:

| Function | Use |
|----------|-----|
| `structured_llm_call(prompt, output_schema, *, feature, label=None, ...)` | Async, returns a validated Pydantic instance |
| `structured_llm_call_sync(...)` | The same call, run synchronously |
| `text_llm_call(prompt, *, feature, label=None, ...)` | Async, returns plain text (coerces provider list-content blocks) |
| `text_llm_call_sync(...)` | The same call, run synchronously |
| `text_llm_call_stream(prompt, *, feature, label=None, ...)` | Async generator yielding text chunks, logged on completion; retries only before the first chunk |
| `text_llm_call_stream_sync(...)` | The same stream as a plain generator, one chunk per `next()` |
| `tool_llm_call(prompt, tools, *, feature, ..., output_schema=None)` | Async tool turn; with a schema, returns tool calls or a validated final answer |
| `tool_llm_call_sync(...)` | The same call, run synchronously |
| `tool_llm_call_stream(prompt, tools, *, feature, ...)` | Async generator yielding `TextDeltaEvent`s, ending with the completed `ToolCallResult`; retries only before the first event |
| `tool_llm_call_stream_sync(...)` | The same stream as a plain generator, one item per `next()` |
| `decision_llm_call(input, questions, *, feature, label=None, ...)` | Async; asks closed questions and returns each answer's probabilities (Google AI Studio only; see [Decision calls](#decision-calls)) |
| `decision_llm_call_sync(...)` | The same call, run synchronously |

`feature` and everything after it are keyword-only. `feature` is the one
required name: it groups the call's records in the logs. A sync form takes
exactly the parameters of its async form, and a test holds every pair to
that.

**A stream's sync form is a plain generator.** `text_llm_call_stream_sync`
and `tool_llm_call_stream_sync` yield the same items as their async forms, one
per `next()`, and fetch each only when you ask for it. Each captures your
context when you call it, so enter `capture_llm_records()` or a run scope
before the call, not between the call and the loop. Leaving a `for` loop early,
calling `close()`, or dropping the generator records the abandonment exactly as
the async form does. Inside async code, use the async forms. A stream retries a
transient failure only before its first item reaches you; see the
[streaming caveat](#tuning-or-opting-out-per-call).

`prompt` is typed `str | Sequence[ChatMessage]` on all chat call functions; a decision call takes `input: str` instead. A plain string becomes one user message. Buffered tool repair re-asks append the rejected round, its errors, and a user instruction to retry the tool request. The sequence form is a conversation, where `ChatMessage` is `Message | AssistantToolMessage | ToolResultMessage`:

- `llmkit.Message` — a `TypedDict` whose `role` is `"system"`, `"user"`, or `"assistant"` and whose `content` is either a string or a list of content-part dicts, the multimodal shape LiteLLM accepts (`{"type": "text", ...}`, `{"type": "image_url", ...}`), forwarded verbatim;
- `AssistantToolMessage` — an assistant turn that requested tools, as `result.to_message()` returns it;
- `ToolResultMessage` — a tool's answer, as `tool_result_message(...)` builds it.

All three are exported so your own prompt builders can be annotated against them rather than against the transport's wire shape: an unknown key (`{"roel": ...}`) or a mistyped role is a type error, and multimodal content type-checks instead of being rejected. Annotate a plain conversation `list[Message]`, and a tool-loop history — which gains assistant tool turns and tool results as it runs — `list[ChatMessage]`.

### Input ownership

Every call takes a private snapshot of its prompt and offered tools when its
async body starts executing, before cache lookup, rate-limit admission or retry
waits. Constructing a coroutine does not take the snapshot; beginning to await
it does. Async streams take it on their first advancement, and sync streams on
the first `next()`. Buffered sync calls take it when the underlying async body
runs on the sync bridge. A sync stream's earlier context capture is separate
from this input boundary.

General outer message and tool sequences are accepted and materialized once.
Nested message data and tool parameter schemas must use exact built-in `dict`,
`list` and `tuple` containers, with exact built-in `str`, `int`, `float`, `bool`
or `None` leaves and string dictionary keys. Repeated acyclic references are
valid; cycles, container subclasses, custom containers, bytes and opaque objects
raise `TypeError` identifying their location before cache or provider activity.
Convert custom data into those plain containers before calling llmkit. This
checks Python data ownership, not provider-specific message fields or content
part kinds. Normal iteration of an outer sequence can run your code; copying
never invokes custom copy or serialization hooks.

Keep inputs stable while copying: a snapshot is not atomic against another
thread mutating them during that step. Once copied, later caller mutations
cannot change the active invocation's prepared requests, retries, cache key or
logged prompt. The library leaves your objects untouched. Provider instances,
model classes and callbacks remain shared behavioral references, so keep their
relevant behavior stable throughout a call. Each new public invocation takes a
new snapshot, including one made by your own outer retry loop.

Retries work from the same private original. Tool repair and Instructor repair
build separate request messages; the logs retain both the original `prompt`
and the prepared [`requests` history](#logging-agent-readable-by-default).
Return values keep their existing shapes. Captured records are separate data,
not a mutable view into future attempts.

Copying adds CPU and memory proportional to the expanded container data; each
prepared dispatch retained in history adds another snapshot. Shared acyclic
subtrees are copied independently. There is no tunable size cap, but available
memory and Python's recursion limit still apply; excessive nesting raises a
path-bearing `TypeError`. Large conversations and many repair attempts can
therefore make preparation and logging appreciably more expensive.

### When a structured answer fails validation

`structured_llm_call` returns an instance of your model that passed its
validation, or raises. When the answer still fails validation after
instructor's in-call repair re-asks (`schema_repairs`, one by default) and the
policy's `validation_max_attempts` fresh attempts, the call raises
`StructuredOutputError`. `tool_llm_call` with
`output_schema=` raises the same type when its final answer fails validation
or the turn carries neither tool calls nor text. The error carries what
failed:

- `schema_name`: the name of your output model;
- `raw_text`: the answer text that failed, unparsed (`None` when there was no text);
- `errors`: Pydantic's errors (`ValidationError.errors()`), each naming the
  failing field in `loc` (malformed JSON reports one `json_invalid` error), or
  `None` when the failure was not a Pydantic `ValidationError`;
- `attempt`, `model` and `provider`: the attempt it ended and where it ran;
- `usage` and `approximate_cost`: the tokens the provider reported for the
  failed attempt and LiteLLM's cost estimate for it (on the structured lane,
  both are totals over every send, the first ask and its repair re-asks; on
  the compose lane, the final turn's), each `None` when not available. The
  attempt's log record carries them too.

The cause is on `__cause__`: instructor's exception on the structured lane,
pydantic's `ValidationError` on the compose lane, and nothing when a compose
turn had no text. The message names each failing field and the reason, never
the answer itself. `StructuredOutputError` is in
`LLM_SCHEMA_ERRORS`, so `except LLM_RECOVERABLE_ERRORS` still catches it. A
transport or permanent provider failure is not a validation failure and keeps
its own type; see [Retries](#automatic-retries-on-by-default).

```python
from llmkit import StructuredOutputError, structured_llm_call

try:
    report = await structured_llm_call(prompt, Report, feature="reports")
except StructuredOutputError as exc:
    for error in exc.errors or []:
        print(error["loc"], error["msg"])
    print(exc.raw_text)
```

A provider response with no choices at all raises the same error, with
`raw_text` `None`, and is re-asked on the same budget.

**Validation is pydantic's strict JSON mode, on every lane**: the structured
call, a cache hit, a compose call's final answer, and tool arguments. Strict
JSON rejects coercions a model did not ask for, such as `"1"` for an `int`,
`1.0` for an `int` or `"yes"` for a `bool`, and still accepts JSON's string
forms of datetimes, dates, UUIDs, enums and decimals. The instance you get is
your class validating the provider's answer text **once**, the same step a
cache hit takes. A validator that transforms its input sees the model's text,
not a re-serialized answer, and a serializer never touches the returned value.
(instructor validates the same text first to drive its repair re-ask, so a
validator with side effects runs twice per paid answer.)

Strict local validation is independent of provider schema preparation. Open
objects and mapping schemas remain intact unless the selected provider route
explicitly requires a stricter wire schema.

An `output_schema` llmkit cannot hold to this contract raises
`UnsupportedSchemaError` (a `TypeError`) before any request: a type that is not
a pydantic `BaseModel` subclass; one of instructor's DSL classes
(`IterableModel`, `Partial`, a simple-type adapter), which instructor turns
into a list or a bare value or validates while incomplete; or a model that
declares one of instructor's async validators (`async_field_validator`,
`async_model_validator`), on itself, a base class or a nested model. No lane
runs those validators, so a declared one would silently not validate.

Validation means your schema, not your meaning: to reject an answer that
validates but is wrong for your purpose, see
[Re-rolling on a semantically-bad result](#re-rolling-on-a-semantically-bad-result).

**The structured-output contract is measured per provider.** Each provider's
structured-output mode and request traits are fixed by llmkit and checked by the
live provider suite on that provider's default model. The model you pass is your
choice: llmkit keeps no per-model list, and it runs any model under its
provider's pinned mode. A provider you define yourself, by subclassing
`BaseProvider` or implementing `LLMProviderInterface`, is a route llmkit has not
measured: it accepts whatever instructor mode you name. Every answer is still
validated against your schema, but a mode that produces empty or
default-filled answers can pass that check, so whether the mode suits your
provider is yours to measure.

### When a text answer is cut off

Every call lane raises `OutputLimitError` when the provider reports
`finish_reason="length"`, including tool turns that requested calls. The
cut-off text is on `exc.diagnostics.partial_text`, beside the reported token
counts, and in the call record. `content_filter` raises `ContentFilterError`;
a mapped `stop` with a demonstrated native failure raises
`ProviderFailureError`. Both inherit `FinishReasonError`, which carries
`finish_reason`, `native_finish_reason`, `partial_text`, `model`, reported
`usage` and `approximate_cost`. The provider answered, so each of these
attempts was paid for: `OutputLimitError` and `FinishReasonError` both expose
its `approximate_cost`, and its log record carries it (on the structured lane,
summed over the attempt's repair sends, like `usage`). These failed answers are
never cached. Structured calls classify
filters and failures before parsing, so they spend no schema-repair re-ask.
Streams deliver their text deltas before raising and yield no completed tool
result; once a delta reached the consumer the stream is never replayed.

Missing or unknown reasons remain complete answers and may be cached. llmkit
never guesses from message text. Native failures are `error`, `ERROR`, `MALFORMED_RESPONSE`,
`MALFORMED_FUNCTION_CALL`, `UNEXPECTED_TOOL_CALL`, `MISSING_THOUGHT_SIGNATURE`
and `TOO_MANY_TOOL_CALLS`. They are consulted only under a mapped `stop`, so
a native cannot override `tool_calls` or `length`.
`ToolCallResult.stop_reason` holds the complete mapped reason and
`native_stop_reason` the native where delivered. Call records preserve them as
`finish_reason` and `native_finish_reason` in the YAML body, outside `index.jsonl`.

Native preservation depends on the LiteLLM route. The table records synthetic
transform inputs at LiteLLM 1.104.0 and 1.106.6; these are not live provider
observations. Buffered rows execute the provider transforms; stream rows
exercise the shared streaming-choice constructor, rather than live provider streams.
A lost native cannot be recovered by llmkit, although mapped
`length` and `content_filter` still receive their usual classification.

| Route | Buffered native reaches llmkit | Streamed native reaches llmkit |
|---|---|---|
| OpenAI | Yes, when different from the mapped reason | Lost before llmkit |
| DeepSeek | Yes, when different from the mapped reason | Lost before llmkit |
| OpenRouter | Yes, when different from the mapped reason | Lost before llmkit |
| Cerebras | Yes, when different from the mapped reason | Lost before llmkit |
| Google AI Studio | Yes, including unchanged reasons | Lost before llmkit |
| Google Vertex AI | Yes, including unchanged reasons | Lost before llmkit |
| Anthropic | Lost before llmkit | Lost before llmkit |
| AWS Bedrock | Lost before llmkit | Lost before llmkit |
| Ollama | Lost before llmkit | Lost before llmkit |

The Moonshot and Alibaba routes have not been measured for native preservation.

```python
from llmkit import OutputLimitError, text_llm_call

try:
    answer = await text_llm_call(prompt, feature="drafting", max_tokens=400)
except OutputLimitError as exc:
    partial = exc.diagnostics.partial_text if exc.diagnostics else None
    ...  # use the partial text, or raise max_tokens and call again
```

A stream yields every chunk it received and then raises from the iteration, so catch the error around the `async for` (or the `for` over the sync form), not the call that creates the stream. The text you already received is the partial answer:

```python
received: list[str] = []
try:
    async for chunk in text_llm_call_stream(prompt, feature="drafting", max_tokens=400):
        received.append(chunk)
except OutputLimitError:
    partial = "".join(received)  # also on exc.diagnostics.partial_text
```

Truncations and content filters are never retried by default; provider failures use the transient retry allowance. All three remain uncached. See [Retries](#automatic-retries-on-by-default).

### Tool calls with a structured final answer

The portable pattern is still **two steps**: run a tool loop with `tool_llm_call`, then make one `structured_llm_call` for the final answer. That works across every provider, including Gemini.

For a measured compose-capable route, pass `output_schema=` to the tool call instead. Each turn is either a normal `ToolComposeResult` with `tool_calls` and `parsed is None`, or a final answer with `parsed` set to your validated Pydantic instance. Anthropic and OpenAI support the combined request; unsupported providers and unsafe legacy Claude models raise `ComposeUnsupportedError` *before any request* with a steer to the portable pattern. A registered config that cannot be built (no API key, a field the provider does not read) raises that build error instead, also before any request.

```python
from pydantic import BaseModel
from llmkit import (
    ChatMessage, Provider, ToolDefinition, make_provider,
    tool_llm_call, tool_result_message,
)

class AddArgs(BaseModel):
    a: int
    b: int

class Answer(BaseModel):
    total: int

# Compose is measured on OpenAI and Anthropic, so this loop names its provider
# on each call, whatever the program registered. The key comes from OPENAI_API_KEY.
provider = make_provider(Provider.OPENAI, model="gpt-4.1-mini")
tools = [ToolDefinition.from_model("add", AddArgs, "Add two integers")]
history: list[ChatMessage] = [
    {"role": "user", "content": "Calculate 2 + 3; use the add tool."},
]

for _ in range(5):  # bound the number of tool turns
    result = await tool_llm_call(
        history, tools, output_schema=Answer,
        feature="calculator", provider=provider,
    )
    if not result.tool_calls:
        assert result.parsed is not None
        print(result.parsed.total)
        break
    history.append(result.to_message())
    for call in result.tool_calls:
        args = call.validated
        assert isinstance(args, AddArgs)
        history.append(tool_result_message(call.id, str(args.a + args.b)))
else:
    raise RuntimeError("Tool loop did not finish within five turns")
```

Use `describe_llm(config).compose_tools_schema`, or `describe_llm(provider=...).compose_tools_schema` for a per-call provider (both from `llmkit.providers`), to choose the optimization without using exceptions. Compose calls preserve the tool lane's retry, rate-limit, usage, and log behavior — including re-asking a round in which every requested call is malformed — and their log schema is `tools+<ModelName>`. The compose lane validates the final text locally, in pydantic's strict JSON mode, and retries a malformed final answer within `validation_max_attempts`; a final-answer re-ask has no repair prompt, so the caller's complete tool history is re-sent. An all-malformed tool round instead gets the buffered tool lane's repair history. When that budget is spent it raises `StructuredOutputError`, the same type the structured lane raises. Every turn cut off by the output-token limit raises `OutputLimitError` before tool arguments or final text are parsed, and is not retried by default. Filtered and failed turns use the same classification as other lanes. Gemini's compose feature remains preview-only, so llmkit deliberately keeps it on the portable path; its `gemini_structured_output="json"` escape hatch is an instructor-mode setting and does not apply here.

### Choosing which tool the model calls

`tool_llm_call`, `tool_llm_call_sync`, `tool_llm_call_stream`, and
`tool_llm_call_stream_sync` take a `tool_choice=` keyword. Leave it `None` (the default) for the provider's own
behaviour, or pass `"auto"`, `"none"`, `"required"`, or `ToolName("weather")` to
force one named tool (`ToolName` is exported; `ToolChoice` is the union type). A
route whose provider does not support `tool_choice` — Ollama — accepts `"auto"`,
which is what it does anyway, and raises `ToolChoiceUnsupportedError` (an
`LlmkitError` and a `ValueError`) for `"none"`, `"required"` and `ToolName(...)`
before the first attempt, so no request is sent and no call record is written,
rather than silently ignoring the setting. Moonshot accepts `tool_choice` with
two measured limits: `ToolName(...)` needs `reasoning_effort="disable"`, and
`"required"` is a request rather than a guarantee (see
[`MOONSHOT` and `ALIBABA`](#moonshot-and-alibaba)).

### Streaming a tool turn

A tool turn returns only once it is complete, so a chat panel rendering
assistant prose gets it in paragraph-sized blobs. `tool_llm_call_stream` yields
that prose as it arrives and then ends with the **same** `ToolCallResult` the
buffered call returns, so your tool loop is unchanged from the result onward:

```python
from llmkit import TextDeltaEvent, ToolCallResult, tool_llm_call_stream

result: ToolCallResult | None = None
async for event in tool_llm_call_stream(history, tools, feature="chat"):
    if isinstance(event, TextDeltaEvent):
        render(event.text)          # token-by-token, as it arrives
    else:
        result = event              # the completed turn; the stream is done

assert result is not None
for call in result.tool_calls:
    ...                             # your loop, exactly as before
```

The completed result is the **last item yielded**, not a return value — an
async generator cannot return one. That is why the two shapes are distinct
types: you discriminate on the type, never on position. Breaking out after the
result is the intended way to stop, and is recorded as a *completed* call;
closing earlier records the partial transcript with `STREAM_ABANDONED_ERROR`.
Cancellation during a pull records `CancelledError`. The turn's `duration_ms`
stops when llmkit assembles the result, before you run the tools.
Blocking code gets the same items, with the same records,
from a plain `for` over `tool_llm_call_stream_sync`.

Three differences from `tool_llm_call`, all deliberate:

- **No `output_schema=`.** Compose is rejected at the signature, so the type
  checker enforces it rather than a runtime raise. Use the portable two-step
  pattern (tool loop, then `structured_llm_call`).
- **Retries stop at the first yielded item.** Once anything has reached you,
  a mid-stream error propagates unretried. A round in which every call is
  malformed and no prose was streamed has yielded nothing, so it is re-asked
  with the buffered lane's repair history, within `validation_max_attempts`
  and the overall attempt ceiling. If prose was streamed first, it raises
  `ToolArgumentError` unretried, whatever the policy lists. A round in which
  only some calls are malformed behaves as on the buffered lane — survivors
  on `tool_calls`, failures on `invalid_calls`.
- **Usage is real, not null.** Like the plain text stream, this lane requests
  `stream_options={"include_usage": True}`, so `result.usage`, the log record's
  `usage`, and the token-rate limiter's debit are all populated. Measured on
  Google's Agent Platform, Anthropic, OpenAI, OpenRouter, Google AI Studio, DeepSeek, Moonshot
  and Alibaba, and on Cerebras, whose LiteLLM route drops `stream_options` but which reports usage
  on the stream regardless; Bedrock and Ollama are covered by the same code path
  but that measurement is still outstanding.

Log records use the `tools-stream` schema and carry the offered `tools`, the
returned `tool_calls`, and `usage`, exactly as the buffered tool lane does.

### When a call doesn't parse

A turn can request several calls at once, and one of them can come back unusable — arguments that aren't JSON, a tool you never offered, arguments the definition's model rejects (validated from the raw JSON string in pydantic's strict JSON mode, so `{"a": "2"}` does not satisfy an `int` field). Nothing has executed at that point, so llmkit **keeps the calls that did parse** and reports each failure on `result.invalid_calls` as the `ToolArgumentError` it raised (carrying the tool name, the call id, and the raw argument string):

```python
result = await tool_llm_call(prompt, tools, feature="assistant")

for call in result.tool_calls:      # every call that parsed and validated
    ...
for error in result.invalid_calls:  # what the model got wrong, if anything
    log.warning("dropped %s: %s", error.tool_name, error)
```

`result.to_message()` is built from `tool_calls` alone, so the assistant turn you append names only the calls you can answer — pair each with a `tool_result_message` and the history has no dangling `tool_call_id` for the provider to reject. A round in which **every** requested call is malformed is re-asked within `RetryPolicy.validation_max_attempts` with the rejected assistant tool-call turn and one `ERROR:` tool result per call, naming the tool, call id and validation error, followed by a user instruction to issue a corrected tool call. Only the latest rejected round is attached; the original prompt appears once. Non-object or invalid JSON arguments are replayed as `{}`, with the raw arguments in the error result; unknown tools are named with the offered alternatives. If any call lacks an id or tool name, the re-ask keeps the original history because the round cannot be paired with results. Exhausting the budget raises `ToolArgumentError`, whose `round_errors` holds every rejection. Strict JSON validation is unchanged. The streaming lane re-asks the same way, but only when the round streamed no prose first; otherwise it raises `ToolArgumentError` unretried. Dropped calls also appear under `invalid_calls` in the call's log record, so a round that quietly lost one never reads as a clean round.

### Telling the model a tool failed

Tools fail — a timeout, a 500, a lookup that finds nothing. Say so with `is_error=True` instead of inventing an envelope:

```python
from llmkit import tool_result_message

try:
    output = run_tool(call)
except ToolFailed as exc:
    message = tool_result_message(call.id, f"{exc}", is_error=True)
else:
    message = tool_result_message(call.id, output)
```

Without a standard flag every application invents its own convention — a JSON wrapper, a bare traceback, a sentence in the result — and the same model recovers differently depending on which one it meets. This is the convention, so it doesn't.

**What the model actually receives.** The flag is llmkit's, not the wire's. There is no field to carry it: LiteLLM's Anthropic translation builds its `tool_result` block from the call id and the content alone (LiteLLM's Anthropic translation still leaves `is_error` commented out at 1.104.0, the then-supported floor — its own source comment records that the OpenAI-normalized shape cannot express the distinction), and an OpenAI-compatible route would forward an unknown key straight to a provider that may reject it. So the transport prefixes the content with `TOOL_ERROR_PREFIX` (`"ERROR: "`, exported so you can recognise or strip it) and drops the key — one rendering, identical on every provider. The flag itself stays on the message you hold and in the original `prompt` the log records. Library-added repair turns appear in `requests` after wire rendering, with `repair: true`, so the log distinguishes them from caller-supplied history. Omitting `is_error` sends exactly the three-key message it always did.

### Tool schemas: hand them over unprocessed

**`ToolDefinition.from_model()` output works on every supported provider as-is. Do not pre-process it.** A Pydantic model with a nested model or an enum renders `$defs` and `$ref` in its JSON Schema, and llmkit forwards `parameters` verbatim — but the transport normalises per provider on the way to the wire. On the Gemini routes (Google's Agent Platform and Google AI Studio) that means `additionalProperties` is stripped, `$defs` is popped, `$ref` targets are inlined, and keywords outside Gemini's `Schema` subset are filtered, so a schema Gemini's API rejects outright when posted raw is accepted through llmkit. Writing your own normalisation layer on top duplicates that work and will drift from it.

The same applies to a **tool that takes no arguments**: `{"type": "object", "properties": {}}` is the portable schema, sent to Gemini as a bare `OBJECT` declaration. You do not need a dummy parameter.

```python
class Unit(StrEnum):
    CELSIUS = "celsius"
    FAHRENHEIT = "fahrenheit"

class Location(BaseModel):
    city: str
    country: str

class ForecastArgs(BaseModel):        # renders $defs + $ref …
    where: Location
    unit: Unit
    days: int

tools = [
    ToolDefinition.from_model("forecast", ForecastArgs, "Look up a forecast"),
    ToolDefinition("current_time", "Get the current time", {"type": "object", "properties": {}}),
]                                     # … and both go over unchanged
```

**Where the guarantee stops.** It is delivery in the provider's accepted subset, not lossless translation: a construct the subset cannot express is *dropped, not errored*. The one to know about is that Gemini accepts `enum` only on string-typed fields, so an enum on an integer or float field is silently discarded and the model sees an unconstrained number. Keep enums as string enums when a Gemini route is in play, or validate the range yourself — `from_model()` validates the model's arguments, in strict JSON mode, locally either way, so a value outside the enum still fails validation on our side.

Both halves are pinned by tests: `tests/providers/test_gemini_tool_schema_transport.py` asserts the transform's output offline (so a transport upgrade that stopped normalising fails the suite), and `test_vertex_tool_schema_roundtrip_live` asserts Google's Agent Platform accepts it live.

### Reusing call options

The call functions (`structured_llm_call`, `structured_llm_call_sync`, `text_llm_call`, `text_llm_call_sync`, `text_llm_call_stream`, `text_llm_call_stream_sync`, `tool_llm_call`, `tool_llm_call_sync`, `tool_llm_call_stream`, `tool_llm_call_stream_sync`, `decision_llm_call`, and `decision_llm_call_sync`) take a block of per-call keyword arguments. When a feature module makes many calls with the same settings, repeating that block at every site is noise. Build an `LLMCallOptions` once and pass it as `options=`:

```python
from llmkit import LLMCallOptions, Provider, structured_llm_call

# Built once per feature module.
RISK_OPTS = LLMCallOptions(
    provider=Provider.GOOGLE,
    temperature=0.0,
    model="gemini-2.5-flash",
    reasoning_effort="high",
    max_tokens=2048,
)

async def extract(prompt: str) -> RiskRegister:
    return await structured_llm_call(
        prompt, RiskRegister, feature="extraction", options=RISK_OPTS
    )
```

`LLMCallOptions` is **frozen** and carries any subset of `temperature` / `model` / `max_tokens` / `reasoning_effort` / `service_tier` / `retry` / `provider` / `timeout` / `cache` / `schema_repairs`. `cache` is read by the buffered families and both forms of the text stream (see [Response cache](#response-cache)); the tool calls never read the response cache, so they ignore an options bundle's `cache` field. `schema_repairs` is read by `structured_llm_call` and its sync form only (see [instructor's in-call schema repair](#instructors-in-call-schema-repair)); the other chat families ignore a valid value but still reject an invalid one. That is what lets one bundle serve every chat call a feature module makes. A [decision call](#decision-calls) is stricter: it honours only `model`, `provider`, `retry` and `timeout`, and a bundle that sets `temperature`, `max_tokens`, `reasoning_effort`, `service_tier`, `cache` or `schema_repairs` raises `ValueError` naming the field. Every field is optional and *unset* by default — an unset field defers to the call's keyword (and through it to the provider the call runs on), so a partially-filled `LLMCallOptions` only supplies the fields you set. Like the call keywords, `temperature` accepts `None` (`LLMCallOptions(temperature=None)`), which requests the provider's default sampling — the same as leaving it unset.

The bundle sets `provider` beside `model` because a model id is spelled for one route (`gemini-2.5-flash` is the Google AI Studio and Google's Agent Platform spelling), so the route and its id travel together. A member is built for each call from `GEMINI_API_KEY`, read then, so a key kept in `.env` is found; see [Switching provider per call](#switching-provider-per-call).

`max_tokens` must be a positive non-bool integer or `None`. `temperature`
must be a finite non-bool `int` or `float`, or `None`; llmkit imposes no
sampling range. These values and `timeout` are validated when a call resolves
its options, not when an `LLMCallOptions` bundle is constructed. Invalid
values raise `ValueError` before a request or cache read.

`feature` is intentionally **not** part of `LLMCallOptions`. It stays a required per-call keyword as a telemetry forcing function: it scopes the per-call log filename and the `index.jsonl` grouping operators grep, so it must be a conscious choice at each call site rather than something defaulted-away into a shared object.

The flat-keyword path is unchanged — pass no `options` and nothing about existing calls changes.

#### Call-vs-config precedence

`model`, `reasoning_effort` and `service_tier` are each a client-wide default you can override per call: set one on `LLMClientConfig` for the whole program, then override it on `LLMCallOptions` or on a single call. The precedence, lowest to highest, is:

**config < `options` < explicit per-call keyword**

A call that passes `provider=` takes the lowest layer from that provider instead: its own `model`, `reasoning_effort` and `service_tier` (as given to `make_provider` or `build_provider`, or the provider's defaults for a `Provider` member, which carries no service tier), not the registered config's.

`service_tier` differs from `reasoning_effort` in one way: an explicit `None`, on the call or on the options, asks for no tier and cancels a configured default, while `reasoning_effort=None` falls back to the provider's configured effort. See [Service tier](#service-tier).

So a value passed directly as a keyword wins — *any* passed value, including `None` or one equal to the documented default. The call functions' mergeable keywords default to the `UNSET` sentinel rather than to real values, so "was it passed" is a structural fact, never inferred by comparing values: `structured_llm_call(..., temperature=0.2, options=LLMCallOptions(temperature=0.9))` runs at `0.2`, and an explicit `model=None` forces the provider/config default even when `options` carries a model. The same holds for `temperature=None`: it overrides a numeric `options` value (`structured_llm_call(..., temperature=None, options=LLMCallOptions(temperature=0.9))` sends no `temperature` field), and a numeric `LLMCallOptions(temperature=0.9)` is used when the keyword is unset. An `LLMCallOptions` field sits between the keyword and the config; when neither the keyword nor `options` supplies a value, the true default applies (`DEFAULT_TEMPERATURE`, `DEFAULT_RETRY_POLICY`, `DEFAULT_SCHEMA_REPAIRS`, or, for `model`/`reasoning_effort`/`service_tier`, the provider the call runs on: the registered config's, or a per-call `provider=`'s own). The same precedence applies to `timeout`: `timeout=5.0` overrides `LLMCallOptions(timeout=30.0)`, while explicit `timeout=None` overrides the options value and sends no timeout. An *unset* `LLMCallOptions` field never overrides config — only a field you explicitly set on the options participates.

`Unset` (the type) and `UNSET` (the value) are exported for one idiom: your own typed wrapper can declare `temperature: float | None | Unset = UNSET` and forward it unconditionally, letting llmkit resolve "not passed" vs "provider default" (`None`) vs a number instead of re-inventing the sentinel. Compare with `is`/`is not` only — never truthiness.

#### Provider-default sampling (`temperature=None`)

llmkit chooses no temperature of its own (`DEFAULT_TEMPERATURE` is `None`), so there are two states on the wire:

| You pass | Meaning | Wire |
|---|---|---|
| *(nothing)* | provider's built-in default sampling | **no `temperature` key at all** |
| `temperature=None` | the same as passing nothing | **no `temperature` key at all** |
| `temperature=0.5` (any number, incl. `0.0`) | your value, passed to LiteLLM | `temperature: 0.5` when supported; LiteLLM or the provider may drop or refuse it (see below) |

"Wire" describes the requested sampling fields. llmkit omits an unset
temperature, and its supported LiteLLM versions preserve that omission on
both direct Gemini routes. Explicit values remain subject to LiteLLM and
provider handling, including the refusal path below.

`None` is accepted on every call surface — structured, plain-text, streaming, tool calls, and the sync wrappers — both as a direct keyword and through `LLMCallOptions`. When the resolved value is `None`, llmkit omits the `temperature` kwarg from the provider request entirely (an identity check, so `0.0` is never mistaken for unset). Log records reflect the omission: `LLMCallRecord.temperature` is `None` and the YAML sink writes `temperature: null`, for a default call and an explicit `None` alike.

**A refused temperature is omitted, once.** Some models accept no sampling temperature: LiteLLM refuses any value but `1` on GPT-5 models whose effective reasoning effort is not `none` (including a model whose own default effort is not `none`, such as `gpt-5-mini` with no `reasoning_effort` passed) and on Claude 5.5-era models on the Anthropic and Bedrock routes, and a provider may refuse it with an HTTP 400 of its own. On OpenRouter the refusal is a 404 instead: because every request carries `require_parameters` (see [OpenRouter: schema-honoring routing](#openrouter-schema-honoring-routing)), a model none of whose endpoints accepts a temperature answers "No endpoints found that can handle the requested parameters", with routing failed at its `Filter by Parameters` step — measured on 2026-11-03 for `temperature=0` on `openai/gpt-6-luna`. When a 400 names `temperature`, or that OpenRouter 404 arrives on a request carrying one, llmkit re-issues the same request exactly once with LiteLLM's per-call `additional_drop_params=["temperature"]` — never the process-global `litellm.drop_params` — so the call runs at the model's own sampling. The record then shows what was sent, `temperature: null`, rather than the value you asked for, and the `llmkit._litellm` logger warns the first time each model refuses, naming the model and the dropped value; later drops for that model log at DEBUG. If the re-issue fails too, the original refusal is raised. The OpenRouter 404 names no parameter, so when another one was filtered, the re-issue meets the same 404 and the original is raised after one more round trip; OpenRouter's retired-model 404 ("No endpoints found for <model>") is never re-issued. A [cache](#response-cache) hit records the temperature you asked for, because it sent nothing. One limitation: if your process sets the global `litellm.drop_params = True`, LiteLLM drops the value silently, no refusal reaches llmkit, and the record shows your value.

**Gemini sampling.** llmkit requires `litellm>=1.108.16`. LiteLLM 1.108.0 removed the Gemini 3 fallback that inserted `temperature = 1.0` when none was supplied ([BerriAI/litellm#45107](https://github.com/BerriAI/litellm/pull/45107)). On both Google AI Studio and Google's Agent Platform (Vertex AI), default calls and `temperature=None` therefore leave `temperature`, `top_p`, and `top_k` out of the transformed request. llmkit never supplies `top_p` or `top_k`. An explicit temperature is passed to LiteLLM; whether it is forwarded, dropped, or refused depends on the installed LiteLLM version and model. When a refusal reaches llmkit and names `temperature`, llmkit re-issues the request once without it, as above. OpenRouter adds no temperature when none is sent.

### Per-request timeout

A caller's `timeout` must be `None` or a finite, nonnegative `int` or `float`,
excluding booleans. Invalid values raise `ValueError` during option resolution,
before logging, cache access or a provider request (at first iteration for a
stream). A provider subclass may still supply an `httpx.Timeout` through
`completion_kwargs()` for LiteLLM alone to apply. Numeric provider timeouts
are checked at send time; invalid values raise `ValueError`, wrapped in
`InstructorRetryException` on the structured lane.

Every call function, including the sync wrappers, accepts `timeout` in
seconds, directly or through
`LLMCallOptions(timeout=30.0)`. It is a deadline llmkit enforces itself: a
provider round trip still waiting when it expires is cut off and raised as a
builtin `TimeoutError` reading `no provider response within 30s`. The number
is also forwarded to LiteLLM. Unset or `None` sets no deadline and sends no
`timeout` keyword, leaving LiteLLM's own request timeout in force
(`litellm.request_timeout`, 6000 seconds on LiteLLM 1.108.0 unless its
`REQUEST_TIMEOUT` environment setting says otherwise). An explicit call value
overrides a provider subclass's `completion_kwargs()` timeout too, and a
timeout that only `completion_kwargs()` supplies is enforced the same way.
`0.0` is accepted and fires at the first wait.

llmkit enforces it because LiteLLM's timeout cannot bound an attempt on its
own. It is an HTTP read timeout, so a provider that keeps the connection open
without sending anything never trips it. On the OpenAI-compatible routes the
SDK also retries a timed-out request inside one call, by default twice.

The value bounds one provider round trip: each transport retry, instructor
schema-repair re-ask and refused-temperature re-issue gets its own timeout.
For a stream, it bounds opening the request, the wait for the first chunk,
and each later wait for the next chunk, rather than the stream's total
duration; the time your code spends between chunks never counts. A breach
before anything reached your code is retried as a fresh attempt. A breach
after a chunk reached you ends the stream with the `TimeoutError`,
unretried, like any mid-stream error. Nothing else cuts a stream between
chunks. The timeout does not include waiting for a rate-limiter slot or retry
backoff sleeps. Timeout errors are transport errors and are retried with a
fresh timeout per attempt; pass `retry=NO_RETRY` to turn those retries off.
A cut attempt counts as a timeout for the rate limiter, which treats timeouts
as neutral: they neither shrink adaptive concurrency nor count toward opening
the circuit breaker, though a half-open breaker's probe that times out
re-opens it, as any failed probe does. On `structured_llm_call` the `TimeoutError`, like every transport
error, reaches you inside instructor's `InstructorRetryException`, with the
timeout as its `__cause__`.

The attempt's [log record](#logging-agent-readable-by-default) says what happened. A cut attempt
records the `TimeoutError` as its `error`, not the abandoned-stream marker,
and a streamed attempt records `first_chunk_ms`, the time to its first chunk.

The sync wrappers behave the same way: the sync bridge adds no whole-call
ceiling of its own, and a sync stream adds no limit to each wait for its next
item beyond this one. This setting is not a whole-call deadline on either
form; the retry budget and each request's timeout are what bound a call,
with, when a response cache is configured, the cache's own `timeout` on each
store read and write (see [Response cache](#response-cache)).

### Contracts as JSON-schema dicts

If your structured-output contract is a **JSON-schema dict** — typically because the same schema is shared with a Node backend or a frontend — `model_from_json_schema(schema)` converts it to a Pydantic model at runtime, so you don't hand-write the converter (and re-discover its footguns). Build the model **once and reuse it**; `structured_llm_call` stays Pydantic-model-only and takes the result as `output_schema`.

```python
from llmkit import model_from_json_schema, structured_llm_call

INVOICE_SCHEMA = {                       # shared with Node / the frontend
    "title": "Invoice",
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "total": {"type": "number"},
        "status": {"enum": ["open", "closed", "void"]},
        "note": {"type": ["string", "null"]},          # optional, nullable
        "lines": {"type": "array", "items": {"$ref": "#/$defs/Line"}},
    },
    "required": ["id", "total", "status", "lines"],
    "$defs": {
        "Line": {
            "type": "object",
            "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
            "required": ["sku"],
        }
    },
}

Invoice = model_from_json_schema(INVOICE_SCHEMA)   # build once, at import

result = await structured_llm_call(
    prompt="Extract the invoice.",
    output_schema=Invoice,                         # reuse on every call
    feature="billing",
)
```

The factory snapshots the original schema and builds a **schema-backed Pydantic
root model**. The original schema governs local validation before coercion and
again over the default JSON serialization. Changing your input schema later
does not change an existing model's contract. Caller-written Pydantic models
keep their existing interface.

```python
invoice = Invoice.model_validate({
    "id": "INV-1", "total": 12, "status": "open", "lines": [], "note": None,
})
invoice.root["id"]                 # "INV-1"
invoice.root["lines"]              # ordinary lists and dictionaries
invoice.model_dump()               # the original JSON object, including note: None
invoice.model_dump_json()          # JSON text with "note": null
```

**Migration from generated fields:** replace `Invoice(id=...)` with
`Invoice.model_validate({...})`, and replace `invoice.id` with
`invoice.root["id"]`. Nested objects are dictionaries and arrays are lists;
there are no generated property entries in `model_fields`. `model_dump()`
returns the JSON object directly. Explicit nulls are preserved by default and
absent keys stay absent; `exclude_none` no longer has llmkit's former optional
null preservation policy. Extra keys follow the schema: absent
`additionalProperties` permits them, `false` rejects them, and a schema value
validates their values. Propertyless objects are supported. Defaults are
annotations and never fill missing values. A title-less schema gets the name
`JsonSchemaModel`; `name=` sets it explicitly.

A schema-backed model also works with `ToolDefinition.from_model`: declare an
object schema, and read the validated arguments from the handler's `.root`.

#### Schema constraints

Local validation uses `jsonschema` over the original schema, including
`pattern`, `multipleOf`, `const`, `uniqueItems`, composition (`allOf`, `anyOf`,
`oneOf`, `not`, conditionals), and rules inside nested properties, array items,
and referenced definitions. Invalid instances raise Pydantic `ValidationError`
with instance and schema locations and use the existing bounded repair loop; an
answer still invalid when that loop is spent surfaces as
`StructuredOutputError`, with those errors on its `errors`. Validator engine
faults use `SchemaEngineError` and fail without response repair. Structured
calls may carry it inside Instructor's exception wrapper;
`llmkit.exceptions.underlying_provider_error` retrieves that cause. No legacy
path silently drops validation rules.

The supported dialects are **draft-07, 2019-09, and 2020-12**. `$schema` selects
the dialect; omission selects 2020-12, and any other dialect is rejected during
construction. Subresources must use the same dialect as the root; a nested
`$schema` selecting a different dialect is rejected. The root, after resolving
a root reference, must declare the single string `"type": "object"`. Array, scalar, nullable-object, and typeless
roots remain unsupported. Applicators alongside an object type are supported.
Malformed known keywords, unsupported required vocabularies, unavailable
references, and recursive references fail at construction with schema locations.
References resolve only against resources within the supplied document; llmkit
never fetches schemas over the network. Dialect rules govern reference siblings
(in particular, draft-07 ignores assertion siblings of `$ref`).

Unknown keywords and vendor extensions are annotations, including arbitrary JSON
payloads; they do not become validation rules. `default`, `examples`, `title`,
`description`, `$comment`, `deprecated`, `readOnly`, and `writeOnly` likewise do
not alter data. **`format` is an annotation by default.** Opt into assertions
with `model_from_json_schema(schema, assert_formats=True)`. Construction then
fails for formats absent from the installed format checker, including formats
whose optional checker dependencies are unavailable.

JSON integers remain exact Python integers, including values above `2**53`.
Floating-point values use Python double precision: `9007199254740993.0` is
rounded before validation, and floating-point `multipleOf` arithmetic can reject
`0.3` against `0.1`. Non-finite numbers (`NaN`, infinity, or overflow such as
`1e400`) are rejected. Patterns use Python `re`; ECMA-only regex syntax that
Python cannot compile fails during construction.

The schema sent to a provider is **generation guidance**, separate from the
local validation authority. Each `model_json_schema()` call returns a fresh
adapted copy: `$schema` is omitted, acyclic references are inlined (including
bare references), and the definition containers are removed. Caller composition
remains present; llmkit does not flatten arbitrary intersections. Existing route-specific LiteLLM filtering can
limit the guidance a provider sees, but never weakens local validation. A
provider rejecting guidance surfaces its error rather than causing a silent
schema downgrade. The OpenRouter strict upgrade applies only to plain object
roots with absent or false `additionalProperties` and no unsupported strict
composition, whose nested objects are all closed (`additionalProperties: false`)
and whose objects list every property in `required`; other shapes remain
non-strict and use local validation and repair.
The live suite exercises a schema with `pattern` and `const` on each shipped
provider route, including Gemini's `"json"` strategy; these cases add real calls,
cost, and potential failures to the weekly live check.

### Decision calls

`decision_llm_call` asks a decision model closed questions about one input.
The model writes no text. For each question it returns the probability of
each possible answer. It is llmkit's one call that is not a chat completion:
it goes through LiteLLM's decisions surface (`litellm.adecisions`), not
`litellm.acompletion`.

Questions use LiteLLM's vendor-neutral vocabulary:

- `PredicateQuestion(instructions)` is a yes/no question. Its
  `PredicateAnswer` has `probability`, the probability of yes, from 0 to 1.
  It has no confidence: the provider returns none, and llmkit does not
  compute one.
- `ChoiceQuestion(instructions, choices)` picks one of 2 to 255 options. Each
  option is a `ChoiceOption(value, description=None)` or a bare `str` or
  `bool`. Its `ChoiceAnswer` has `choice` (the picked option's value),
  `probabilities` (a tuple of `ChoiceProbability(value, probability)` in the
  question's order) and `confidence` (`None` when the provider returns none).
- `ScoreQuestion(instructions, levels)` places the input on a scale of 2 to 10
  levels, lowest first. Each level is a `ScoreLevel(label, description=None)`
  or a bare `str`. Its `ScoreAnswer` has `score`, a float on the levels'
  positions (0 is the lowest level; it is not a label), `probabilities` (a
  tuple of `ScoreProbability(value, label, probability)`, lowest first, where
  `value` is the level's position) and `confidence`.

Pass the questions as a mapping from name to question, 1 to 128 of them. The
answers come back under the same names, in the same order.

```python
from llmkit import (
    ChoiceQuestion,
    LLMClientConfig,
    PredicateAnswer,
    PredicateQuestion,
    Provider,
    ScoreQuestion,
    configure_llm_client,
    decision_llm_call_sync,
)

# The key comes from GEMINI_API_KEY.
configure_llm_client(LLMClientConfig(provider=Provider.GOOGLE))

result = decision_llm_call_sync(
    "My invoice was charged twice, please fix it today.",
    {
        "spam": PredicateQuestion("Is this message spam?"),
        "team": ChoiceQuestion("Which team should handle it?", ["billing", "support", "sales"]),
        "urgency": ScoreQuestion("How urgent is it?", ["low", "medium", "high"]),
    },
    feature="triage",
)
spam = result.answers["spam"]
assert isinstance(spam, PredicateAnswer)
print(spam.probability)       # the probability of yes
print(result.answers["team"]) # ChoiceAnswer(choice='billing', probabilities=(...), confidence=..., type='choice')
```

`result` is a `DecisionResult`. It holds `answers` (read-only, keyed by
question name), `usage` (a `TokenUsage`; decision models charge input tokens
only, so `completion_tokens` is normally 0), `approximate_cost` (LiteLLM's
estimate in USD, or `None`) and `model`. The async form,
`await decision_llm_call(...)`, takes the same arguments.

- **Google AI Studio only.** The call runs on llmkit's `GoogleProvider`,
  including one built with a custom `base_url`. Any other provider, including
  a subclass or a provider class you wrote, raises
  `DecisionRouteUnsupportedError` before the call is logged, rate limited or
  sent.
- **Default model.** With no `model` on the call or in `options`, the call uses
  `gemini-decision-1` (`llmkit.decisions.DEFAULT_DECISION_MODEL`). It never
  uses the provider's configured model, which is a chat model.
- **Settings.** The call takes `model`, `provider`, `retry` and `timeout`,
  directly or through `options=`. It has no temperature, output length,
  reasoning, service tier, response cache, schema repair or `on_result`. An
  `LLMCallOptions` that sets `temperature`, `max_tokens`, `reasoning_effort`,
  `service_tier`, `cache` or `schema_repairs` raises `ValueError`. A
  reasoning effort or service tier configured on the provider is a chat
  setting and is not sent.
- **Refusals.** LiteLLM reports a refusal when the provider leaves a question
  unanswered or answers it with the wrong kind of answer. Any refusal raises
  `DecisionRefusedError` for the whole call. Its `refused` names the refused
  questions; its `answers`, `usage` and `approximate_cost` carry the rest of
  the paid attempt. It is not retried by default; list it in
  `RetryPolicy.retry_on` to retry it. The attempt's record is an error record
  whose `response` holds the answered questions. No refusal from Google has
  been observed.
- **Retries.** Transient errors are retried as on every call (see
  [Retries](#retries)). Each attempt is its own record.
- **Rate limits.** The call shares the Google AI Studio route's rate-limit
  budget, adaptive limit and circuit breaker with that route's chat calls
  (see [One budget per endpoint](#one-budget-per-endpoint)). A burst of slow
  chat calls on the route delays decision calls too. The input tokens are
  debited from the route's tokens-per-minute budget.
- **No cache.** Decision calls never read or write the
  [response cache](#response-cache).
- **The record.** Each attempt writes one record with `schema: decision`.
  `prompt` is the input text, `response` holds the answers keyed by question
  name, and `questions` holds the questions asked, in the same shape LiteLLM
  sends. The chat-only fields (`temperature`, `max_tokens`, `tools`,
  `finish_reason` and the rest) are `null`, and `requests` is empty. See
  [The record format is a versioned contract](#the-record-format-is-a-versioned-contract).

**Measured.** On 2026-12-15 the live suite's `test_google_decision_live`
passed against Google AI Studio at LiteLLM 1.113.5 and again at the declared
floor, 1.108.16. Its one `decision_llm_call` asks a predicate, a three-option
choice and a three-level score question. Both runs reported 221 input tokens,
0 output tokens and an `approximate_cost` of 2.21e-05 USD (LiteLLM prices
`gemini/gemini-decision-1` at 1e-07 USD per input token), returned identical
probabilities, and took about 0.4 s of wall time. The predicate answer had no
confidence; the choice and score answers had one. 1.108.16 is the first
LiteLLM release that ships `GeminiDecisionsConfig`; 1.108.15 and earlier lack
it.

## Rate limiting

Rate limiting is **on by default**, scoped **per provider** (keyed by the effective provider name, matching how logging records it), across three independent dimensions. A provider built with an explicit `base_url` on another host or port than the provider's own endpoint is its own route, with its own budget and its own name: see [One budget per endpoint](#one-budget-per-endpoint).

- **Concurrency** — **on by default**, default cap **8 concurrent calls per provider**: enough headroom for the fan-out workloads consumers actually run, while still bounding a self-inflicted burst; lower it for a tightly-metered account, raise it for a local Ollama server. This cap is also **adaptive by default** — it backs off when a provider signals overload and recovers automatically (see [Adaptive concurrency](#adaptive-concurrency) below). The cap binds async callers and the `*_sync` wrappers alike — and because every `*_sync` call runs on llmkit's single persistent event loop, a thread-pool fan-out of sync calls shares one per-provider cap. One caveat follows from the concurrency gate being bound to a single loop: a process that drives calls on more than one loop (e.g. running the async call functions on its own event loop *and* the `*_sync` wrappers on the persistent loop) caps each loop's population independently, so it can momentarily hold up to *loops* × the cap per provider; the adaptive limit and the RPM/TPM budgets are shared across all of them.
- **Requests per minute (RPM)** — **opt-in**, off by default. A per-provider request-rate ceiling.
- **Tokens per minute (TPM)** — **opt-in**, off by default. A per-provider token-rate ceiling, debited by each call's measured token usage.

The numbers live in a `RateLimitPolicy(max_concurrent=8, rpm=None, tpm=None, breaker_cooldown=30.0)`, and `configure_rate_limit(policy=..., overrides=..., enabled=..., adaptive=..., breaker=...)` sets them. `policy` is the budget every provider runs under; `overrides` maps a provider (a `Provider` member or a provider instance) to the policy that provider runs under instead, for an account whose limits differ. A provider uses its override if it has one and the default policy otherwise; the two are never merged field by field, so build an override from the default with `dataclasses.replace(...)` when you want to change one number. Each call changes only the keywords it passes and keeps the rest, so setting `policy=` at startup and `breaker=True` later leaves both in force. Passing `overrides=` replaces the whole map: `overrides={}` removes every override. Inside a policy, `rpm=None` or `tpm=None` turns that dimension off for the providers running under it. `max_concurrent`, `rpm` and `tpm` must be positive integers (not a bool, and not a float such as `3.5e3`), and `breaker_cooldown` must be finite and positive; `RateLimitPolicy(...)` raises `ValueError` for anything else. A `Provider` member keys the provider's own endpoint and an instance keys its own route, so a provider built with a `base_url` elsewhere is overridden by passing that instance ([One budget per endpoint](#one-budget-per-endpoint)). An override keyed by a string, a non-policy value, or two keys for one route raises before anything changes. Every call also clears the per-provider limiter state, so configure at startup rather than mid-run. `get_rate_limit_config()` reads back the effective `enabled` / `adaptive` / `breaker` switches, the default `policy` and the `overrides` keyed by the name each route logs under (handy to log or assert at startup), and `get_rate_limit_policy(Provider.OPENAI)` returns the policy one provider runs under on its own endpoint (pass a provider instance to ask about that instance's route); `configure_llm_logging(sink)` swaps the log sink (below). The `breaker` switch arms the opt-in per-provider [circuit breaker](#circuit-breaker).

```python
from llmkit import Provider, RateLimitPolicy, configure_rate_limit

# Stay under a metered account's published per-minute limits:
configure_rate_limit(policy=RateLimitPolicy(rpm=3_500, tpm=2_000_000))

# An account with tighter limits on one provider gets its own policy:
configure_rate_limit(
    overrides={Provider.ANTHROPIC: RateLimitPolicy(max_concurrent=4, rpm=50, tpm=40_000)},
)
```

### One budget per endpoint

A budget belongs to a **route**: a provider and the endpoint it is called at. A provider built with an explicit `base_url` whose host or port differs from the provider's own endpoint is a different route. It is rate limited apart from the provider's own calls, and it reports a name made of the provider's name and the endpoint's host in brackets:

```python
from llmkit import Provider, RateLimitPolicy, configure_rate_limit, get_rate_limit_policy
from llmkit.providers import make_provider

openai = make_provider(Provider.OPENAI, api_key=openai_key)
moonshot = make_provider(Provider.OPENAI, api_key=moonshot_key, base_url="https://api.moonshot.ai/v1")
openai.name    # "OpenAI"
moonshot.name  # "OpenAI (api.moonshot.ai)"

configure_rate_limit(overrides={
    Provider.OPENAI: RateLimitPolicy(max_concurrent=4),  # OpenAI's own endpoint only
    moonshot: RateLimitPolicy(max_concurrent=16),        # that route only
})
get_rate_limit_policy(moonshot).max_concurrent  # 16
```

That name is the `provider` in call records, in `describe_llm(...).provider_name`, in `CircuitOpenError` and `BackpressureEvent.provider` (lower-cased there), and in llmkit's error messages. The same holds for every provider that accepts a `base_url`: a proxy in front of Anthropic is `Anthropic (proxy.example)`, and an Ollama server at another address is `Ollama (gpu-box:11434)`.

- **Only host and port select a route.** The path is left out, so two URLs on one host share a budget. The port appears in the name only when the URL carries one other than its scheme's default. `https://api.openai.com`, `https://api.openai.com/v1/` and `https://api.openai.com:443/v1` are all plain `OpenAI`.
- **Hosts are compared as written**, with no name resolution: `http://127.0.0.1:11434` is `Ollama (127.0.0.1:11434)`, a different route from the default `http://localhost:11434`.
- **Only a `base_url` you pass counts.** An endpoint taken from an environment variable such as `OPENAI_BASE_URL` keeps the plain provider name and the provider's own budget.
- **A `Provider` member means the provider's own endpoint**, wherever a member is accepted for the limiter: `overrides`, `get_rate_limit_policy` and the [hand-join functions](#joining-the-global-rate-limit-directly). Pass the instance to address another route.
- **`GOOGLE` has no default endpoint** of its own, so any `base_url` passed to it is a named route.

RPM and TPM are **opt-in** because the right per-minute number is the metered limit of *your* account, with no safe default to assume. Concurrency defaults to 8; tune that cap for your account and workload too. Leaving them unset applies **no throttle** on those dimensions. The binding limit on a metered cloud account is usually RPM/TPM rather than concurrency, so a migrator coming from a requests-per-minute knob should set the policy's `rpm` — **the concurrency cap does not stand in for an RPM limit** (the two limit different things, and an old RPM tuning otherwise goes inert). Both use a per-provider **token bucket**, which tolerates a small burst above the configured ceiling and then smooths to the sustained rate. That burst is deliberately small — `min(max_concurrent, rpm)` requests for RPM, roughly one second of tokens for TPM — *not* a full minute's quota. The burst uses the `max_concurrent` of the same policy as the `rpm`, so an override's burst follows the override. Against a provider that enforces a strict fixed minute window, the burst is the worst-case overshoot, so its *relative* size scales with your limits: with the default `max_concurrent=8` it is negligible at `rpm=3_500` (~0.2%) but a meaningful fraction of a small limit (8 extra requests on `rpm=50` is 16%). A tightly-metered account should lower `max_concurrent` (which shrinks the RPM burst with it) or set `rpm` a little below the published number to leave headroom. When the RPM ceiling does make calls wait, they are admitted in **arrival order** (FIFO): a late arrival cannot jump the queue ahead of a caller already waiting *on the same event loop*, so no caller on that loop is starved under sustained saturation. The queue is **per loop**, exactly like the per-loop concurrency caveat above — a process that drives the same provider across more than one loop (the async call functions on its own loop *and* the `*_sync` wrappers on the persistent loop) gets per-loop FIFO rather than one global arrival order across them. (Host code that [joins the limiter directly](#joining-the-global-rate-limit-directly) through the synchronous `rate_limit_acquire_sync` orders on its own independent ticket queue as well.) The aggregate rate stays exact regardless of how the queues interleave. Both streamed lanes request usage and debit TPM when the stream runs out; abandoned streams have no terminal usage to debit.

### Adaptive concurrency

The per-provider concurrency limit is **adaptive by default**: when a provider pushes back with an overload signal (HTTP **429 / 503 / 529**), llmkit lowers that provider's in-flight limit, and raises it back toward `max_concurrent` once the provider stops pushing back — a TCP-style additive-increase / multiplicative-decrease (AIMD) loop, with **zero per-account tuning**. It *discovers* a safe concurrency under a sustained-overload window that a fixed cap cannot ride out, and is the library-side generalization of a hand-tuned RPM ceiling.

It only ever lowers the limit *below* `max_concurrent`, never above, so a provider that never throttles behaves **identically to a fixed cap** — adaptive concurrency is a no-op until the provider actually pushes back. The decrease only fires when you were genuinely *saturated* (running at the limit when the throttle arrived), so an isolated throttle received while running well under the cap doesn't penalise a healthy provider; recovery is paced by wall-clock time, so it is bounded regardless of how slowly your workload trickles. It is, honestly, a **trade**, not a free win: during a real overload it deliberately runs narrower (which is correct), and the residual cost is a brief reduced-width window after the provider recovers. Turn it off with `configure_rate_limit(adaptive=False)` to pin the limit at `max_concurrent`. (Adaptive concurrency is also a strong complement to `Retry-After`, [below](#retries) — the retry waits as the provider directs, while the fleet as a whole backs off.)

```python
from llmkit import configure_rate_limit

configure_rate_limit(adaptive=False)  # fixed cap at max_concurrent, never adjusted
configure_rate_limit(adaptive=True)   # adaptive again (the default)
```

### Observing backpressure

Install a `backpressure_callback` to *see* the adaptive limiter move in real time — for metrics, a budget-visibility dashboard, or just logging. `event.provider` is the lower-cased name the budget is keyed by, which for [a route on another endpoint](#one-budget-per-endpoint) contains spaces, brackets and dots (`openai (api.moonshot.ai)`), so pass it to a metrics system as a tag value, not as part of a metric name. The callback receives a `BackpressureEvent(provider, old_limit, new_limit, reason)` each time a provider's limit changes (`reason` is `"throttle"` or `"recover"`) or — when the circuit breaker is armed, [below](#circuit-breaker) — the breaker changes state (`"breaker_open"`, `"breaker_half_open"`, `"breaker_closed"`). It is read from a context variable — like `retry_progress_callback` — so it propagates across the `run_sync` boundary; install it once around your fan-out.

```python
from llmkit import backpressure_callback, BackpressureEvent

def on_backpressure(event: BackpressureEvent) -> None:
    print(f"{event.provider}: {event.old_limit} -> {event.new_limit} ({event.reason})")

with backpressure_callback(on_backpressure):
    ...  # calls here report every adaptive limit change to on_backpressure
```

Ordinary callback exceptions are caught and logged; cancellation and process interrupts propagate. Callbacks run inline and must not block: there is no separate callback deadline, and a blocked callback delays the call and its event loop.

### Circuit breaker

Adaptive concurrency drives a struggling provider's limit *toward 1*; the **circuit breaker** stops calls when the provider appears unavailable. It is **opt-in and off by default** — arm it with `configure_rate_limit(breaker=True)`. Its rolling window counts successes and outages: throttles (429/503/529), transient server errors (500/502/504), and connection failures. Once at least half of the last 20 counted outcomes are outages, each new call raises `CircuitOpenError` immediately, holding no concurrency slot and deducting no RPM token. The open period lasts the provider's policy's `breaker_cooldown` seconds, **30 by default**.

After that period, one process-wide probe tests recovery. A success closes the breaker; an outage reopens it for another cooldown. Caller deadlines, SDK timeouts without an outage HTTP status, cancellation, authentication and validation failures are neutral: they neither fill the outage window nor claim recovery. A neutral probe releases its claim so the next caller may probe immediately. A short caller-selected deadline is not evidence that a provider is down. A positive outage HTTP status takes precedence over exception inheritance: a provider HTTP 504 counts even though LiteLLM represents it as a timeout.

```python
from llmkit import CircuitOpenError, RateLimitPolicy, configure_rate_limit, structured_llm_call

configure_rate_limit(breaker=True, policy=RateLimitPolicy(breaker_cooldown=15.0))  # default cooldown is 30s

try:
    result = await structured_llm_call(prompt, MySchema, feature="extract")
except CircuitOpenError as exc:
    ...  # the breaker is open for exc.provider — fall back fast, don't hammer it
```

It is **off by default** on purpose. Adaptive concurrency reduces load below your cap; the breaker instead refuses calls while it is open, so the host chooses whether to enable it. `CircuitOpenError` is in `LLM_RECOVERABLE_ERRORS` for fallback handling, but the default retry policy never retries it. A caller can explicitly list it in `RetryPolicy.retry_on` to opt in. Each provider has its own breaker. The window and trip fraction are internal mechanisms; `breaker_cooldown` is a caller-owned wait budget on the `RateLimitPolicy`, so a provider with an override uses the override's cooldown; it must be finite and positive.

### Joining the global rate limit directly

llmkit's own call functions already pass every provider call through the
global, per-provider limit (concurrency on by default; RPM/TPM when
configured). If your app issues provider calls **outside** those functions —
for example a LangChain chat-model wrapper that calls the provider itself — you
can join the same per-provider budget by hand with the module-level acquire
functions. A `Provider` member joins the budget of that provider's own
endpoint; to join [a route on another endpoint](#one-budget-per-endpoint), pass
the provider instance built with that `base_url`:

```python
from llmkit import Provider
from llmkit.rate_limiting import (
    rate_limit_acquire_async,
    rate_limit_acquire_sync,
)

# Async path (e.g. an async _agenerate):
async with rate_limit_acquire_async(Provider.OPENAI) as slot:
    response = ...  # one slot held against OpenAI's budget
    slot.record_tokens(response.usage.total_tokens)  # debits TPM (no-op when off)

# Sync path (e.g. a synchronous _generate / _stream):
with rate_limit_acquire_sync(Provider.OPENAI) as slot:
    response = ...  # one slot held against OpenAI's budget
    slot.record_tokens(response.usage.total_tokens)
```

The argument is a **`Provider` member** or a **provider instance**: the member
joins the budget llmkit's own calls on that provider charge, and an instance,
including one of your own provider classes, joins the budget of its `name`. A
plain string such as `"openai"` raises `TypeError`, so a misspelt or outdated
name cannot quietly start a separate budget. Each provider has an independent
budget on every dimension, built from that provider's override if
`configure_rate_limit(overrides=...)` gave it one and from the default policy
otherwise, so a hand-joined slot runs under the same numbers as llmkit's own
calls on that provider. A slot held through `rate_limit_acquire_sync` counts
against the same RPM/TPM buckets, adaptive limit and circuit breaker as llmkit's
own calls, but its in-flight slots are counted separately from theirs, like a
second event loop's (see the concurrency caveat above). Each
context manager yields a `RateLimitSlot`; call its `record_tokens(...)` once you
know the call's token usage to debit the TPM budget (a no-op when TPM is off).
Both are no-ops when rate limiting is disabled, and they share the exact
throttle llmkit's own call paths use, so a hand-joined slot counts against the
same budgets.

To check whether limiting is currently active, read the effective config rather
than reaching into the limiter:

```python
from llmkit.rate_limiting import get_rate_limit_config

if get_rate_limit_config().enabled:
    ...
```

`get_rate_limit_config().enabled` is the public way to ask whether limiting is
on; `GlobalRateLimiter` in `llmkit.rate_limiting` is internal machinery, not
part of the public surface.

## Logging: agent-readable by default

Logging is on from `import llmkit`, with nothing to set up. The default sink,
`LocalYamlLogSink`, writes to `data/llm-logs/` under the nearest directory
holding a `pyproject.toml` or `.git` (a per-user directory outside any project;
see [Where the logs go](#where-the-logs-go)) and deletes files older than 30
days (see [Retention](#retention-bounded-by-default)). Turn it off with
`configure_llm_logging(None)`, or without a code change with `LLMKIT_LOG=off`
in the environment. The first write logs one line naming the directory and the
retention, but it is an INFO line on the `llmkit.logging` logger, so Python's
default logging setup does not show it. `llmkit.default_log_dir()` tells you
where a run started from the current directory will write;
`llmkit.get_log_sink().log_dir` is the directory the running sink actually
uses. The two can differ when the project folder cannot hold files: the sink
then falls back to the per-user directory, with one WARNING (see
[Where the logs go](#where-the-logs-go)).

The default sink stores what each attempt asked and answered, in full and
without automatic redaction:

- the prompt as you passed it: system turns, user and assistant turns, tool
  results, and multimodal parts, including inline base64 images and files,
  verbatim unless you set a [blob limit](#limiting-inline-images-and-files-max_inline_blob_bytes);
- the tool definitions offered and the tool calls returned, with their
  arguments;
- `requests`, a second copy of the messages as each dispatch sent them,
  including the rejected answers that in-call repairs send back to the model;
- the answer in `response`, the unfinished, filtered, failed or rejected text in
  `partial_text`, and `error`, whose exception message can quote what the
  provider sent.

Because the prompt and `requests` each carry it, an inline image is stored at
least twice per attempt (three times when a repair re-sends it), so a 1 MB
image makes a record of about 2.7 MB. `LocalYamlLogSink(max_inline_blob_bytes=...)`
replaces each large inline image or file with a short marker instead; it is off
by default (see [Limiting inline images and files](#limiting-inline-images-and-files-max_inline_blob_bytes)).
Treat the files as sensitive: turn logging off or give the sink a
[`transform`](#redacting-records-transform) that redacts or skips records
before sending data you do not want stored. See [Security: scope](SECURITY.md#scope).

`LocalYamlLogSink` (the default) writes **three** things to the log directory:

1. **One YAML file per call, laid out verdict-first.** The file opens with a one-line `#` header — `ok`/`ERROR`, feature/label, resolved model, schema, duration, approximate cost — so `head -1 *.yaml` triages a whole run (the second header line carries the timestamp plus `call=<id> attempt=<n>`, so retries of one logical call — including passes of your own `with_retries` loop — are joinable from the file heads alone, then `repairs=<n>` when the attempt re-asked the model about an answer it rejected, `cache=hit` when the [response cache](#response-cache) supplied the attempt's answer, and ends `retry=<value>` when the record carries the retry layer's decision about a failed attempt (see `retry` below)). Unless your own retry loop drove the call, `head -2` on one failed attempt says whether its call tried again or stopped there. Small metadata is next; the large `partial_text`, `response`, `prompt` and `requests` blobs are last, so the *head* of the file is the whole story for most reads.
2. **A compact append-only `index.jsonl`** — one JSON line per attempt across the active file and its [rotated generations](#retention-bounded-by-default) (file, timestamp, feature, label, model, provider, schema, run_id, call_id, attempt, cache_hit, duration, queue wait, time to first chunk, cost, error, requested and served service tier, repairs, error type, token counts, process id, transport, the two format stamps, and retry), plus a marker line without `file` counting records lost before reaching disk, written with the installation's next successful write (a lower bound; see **Checking for lost records** below). Cross-call questions — "which calls errored / were slowest / most expensive / the last call for feature X" — are a scan of the index files instead of parsing every YAML.
3. **A short reader's guide, `README.md`**, for an agent or a person opening the folder cold: what one file is, the header's shape, where a rejected answer is, and a few `grep` and `jq` recipes. Its first line is a marker naming the record format it describes. The sink writes it after its first successful write in each folder, and replaces it only when that marker names an older format; a `README.md` without the marker is yours and is never touched. Like the records, it is created owner-only (`0o600` on POSIX).

```yaml
# ok | reports/exec_summary | google/gemini-3.1-flash-lite | Summary | 1840ms | $0.0007
# 2026-06-05T14:22:31.004512+00:00 | call=9f3c21ab attempt=1

format_version: 1
llmkit_version: 0.14.0
timestamp: '2026-06-05T14:22:31.004512+00:00'
feature: reports
label: exec_summary
model: google/gemini-3.1-flash-lite
provider: OpenRouter
transport: provider
schema: Summary
run_id: nightly-eval-2026-06-05
process_id: 48213-5c0e9a1f
call_id: 9f3c21ab54d64f1f8f2c14febc03a7d1
attempt: 1
retry: null
repairs: 0
cache_hit: false
source_call_id: null
temperature: null
max_tokens: null
reasoning_effort: null
tools: null
tool_calls: null
usage:
  prompt_tokens: 812
  completion_tokens: 164
  total_tokens: 976
  cache_write_tokens: null
  cached_read_tokens: null
output_limit: null
finish_reason: stop
native_finish_reason: null
requested_service_tier: null
served_service_tier: null
duration_ms: 1840.2
queue_wait_ms: 0.4
first_chunk_ms: null
approximate_cost: 0.0007
error_type: null
error: null
partial_text: null
response: ...
prompt: ...
requests: ...
```

`prompt` is always the unchanged original input snapshot, as a string or
conversation list, including on tool repair attempts. `requests` is an ordered
list of detached `RequestSnapshot` dictionaries for that record's attempt.
Join records by `call_id` and `attempt` to read the invocation's history. Each
entry has `messages` as prepared for LiteLLM, offered wire `tools`, a `repair`
flag, a `settings` mapping and an `outcome`, described below. The settings
allowlist covers the routed model, stream flag, temperature, max tokens,
reasoning effort, timeout, tool choice, response-format/schema data and
`additional_drop_params`. It also
includes `parallel_tool_calls`, `service_tier` and `speed` when present, as
prepared for LiteLLM. For example, Anthropic's `default` tier appears as
`service_tier: standard_only`.

Across providers, `settings` preserves only three nested fields from
`extra_body` and `stream_options` in their original structure. These are
`extra_body.provider.require_parameters` (boolean),
`extra_body.reasoning.effort` (string) and `stream_options.include_usage`
(boolean). Settings never include credentials, headers, provider objects or
model classes. LiteLLM alone applies a non-numeric provider `timeout`, such as
an `httpx.Timeout` from `completion_kwargs()`, so `settings` omits it.

The history includes each dispatch llmkit controls: normal attempts, buffered
and streamed tool repairs, Instructor's in-call repairs and temperature reissues. A
refused-temperature reissue keeps the temperature setting and adds
`additional_drop_params: [temperature]`, reflecting the arguments handed to
LiteLLM. An entry means dispatch was attempted; it does not prove an HTTP
request reached the provider. SDK-internal retries and transformations are not
observed. Failed, timed-out, cancelled and abandoned dispatches retain their
entries. Cache hits and attempts stopped before dispatch have `requests: []`.
The YAML body carries this history; the compact `index.jsonl` does not.

`repairs` counts the requests in the attempt that re-asked the model about an
answer it rejected, so a record whose verdict is `ok` still says its first
answer was not usable. On the structured lane that is Instructor's in-call
schema repair: the record is `ok` when a repair was accepted, and `repairs` is
how many such rounds there were. A tool turn re-asks on a new
attempt instead, so the attempt whose arguments were rejected is an `ERROR`
record with the rejected arguments in `partial_text`, and the next attempt of
the same `call_id` has `repairs: 1`. A refused-temperature reissue repeats the
request it replaces and is not counted. `repairs` is in the YAML body, the
`index.jsonl` line and, when it is not zero, header line 2, so
`grep -l 'repairs=' *.yaml` lists every repaired attempt.

`retry` says what the call's own retry loop did after a failed attempt, so one
record answers whether its call failed there. `retrying` means the loop
decided to try again. The decision is made before the backoff wait, so a
`retrying` attempt with no later attempt is a call cut off while it waited.
Every other value ends the call's own loop for that `call_id` and names why:

- `final:attempts_exhausted`: `max_attempts` was spent;
- `final:validation_exhausted`: the validation allowance was spent;
- `final:not_retryable`: the error is not one the policy retries;
- `final:output_streamed`: a stream had already yielded output, so it could
  not be replayed;
- `final:cancelled`: a cancellation, an interrupt or an abandoned stream.

A call made with `retry=NO_RETRY` and no loop of your own around it gets its
value from the same rule, typically `final:attempts_exhausted` (its one
attempt spent) or `final:not_retryable`. A stored answer your `on_result`
hook rejects reads `retrying`, because the call goes on to another try.
`retry` is `null` on a successful attempt, and on an attempt that failed with
an ordinary error under a retry loop other than the call's own — your own
[`with_retries`](#retries) or `with_retries_stream` loop, or the loop of an
llmkit call whose `on_result` hook made this call — whose decision llmkit
cannot see: there a call failed only if its highest `attempt` ended in error.
`retry` is in the YAML body after `attempt`, on the `index.jsonl` line and,
when it is not `null`, header line 2, so `grep -l 'retry=final' *.yaml` lists
the attempt that ended each failed call, except a call cut off during a
backoff wait, which ends on a `retrying` attempt with no later attempt.

Each structured-output `requests` entry whose answer reached the schema check
says how that round ended, in `outcome`. `status: accepted` means the answer
passed schema validation; an `on_result` hook that then rejects the parsed
value shows in the record's `error`, not here. `status: rejected` means it
failed and was sent back for repair, or ended the call when the repair
allowance was spent. A rejection's `errors` lists pydantic's validation errors
as `loc` (the field path, as a list), `msg` and `type`, one item per error, so
a reader need not parse the wording of the next entry's re-ask. A custom
validator's message is written verbatim in `msg`. The answer is not copied:
pydantic's `input` and `ctx` are left out, and the rejected answer stays where
it already was, quoted in the next entry's messages or, after an exhausted
repair, in `partial_text`. A value or key that pydantic itself puts in `msg` or
`loc` is kept, though: a discriminated union's unmatched tag appears in `msg`,
and a key refused by `extra="forbid"` or a `dict` field's key appears in `loc`.
Such a fragment is already in the record, in the re-ask message and the error
summary, and each rejected outcome adds one more copy. `errors` is `null` for an accepted answer
and for a rejection that carried no pydantic errors.

```yaml
requests:
- messages: [...]
  tools: []
  repair: false
  settings: {...}
  outcome:
    status: rejected
    errors:
    - loc: [n]
      msg: Field required
      type: missing
- messages: [...]
  repair: true
  ...
  outcome:
    status: accepted
    errors: null
```

`outcome` is `null` on every entry where no answer was judged: text, tool and
compose-lane entries (a rejected tool round is its own `ERROR` record), a send
that failed, was filtered or was truncated, the refused send of a temperature
reissue (the reissue that was answered carries the outcome), and a response
with no choices. The YAML sink writes the key on every entry, `null` when it
is absent, so a `RequestSnapshot` built with only the four keys above is still
valid. The exported `RequestOutcome` and `OutcomeErrorItem` types describe it.

### The record format is a versioned contract

The YAML body's keys and the `index.jsonl` line's keys are a contract for the
parsers and agents that read them. It only grows: a new key is added as
nullable and never removed, renamed or retyped, and a new index key is appended
at the end of the line, so the keys already there keep their order. A file
written before a key existed simply lacks it, so a missing key means an older
file, not `null`. Every record and index line carries two stamps for this.
`format_version` (an integer, currently `llmkit.logging.RECORD_FORMAT_VERSION`,
`1`) changes only when the contract breaks: a key removed, renamed or retyped,
the index keys reordered, or the shape of header line 1 changed. Such a change
ships only in an announced breaking release. `llmkit_version` is the installed
`omg-llmkit` version that wrote the record, from package metadata: it names a
release, not the exact commit of a source checkout. Both open the YAML body; on
the index line they follow every key that existed before them, and `retry`,
added after them, is appended after `llmkit_version`.

Index lines come in kinds. A line with `file` describes one attempt, and the
keys above are its keys. A line without `file` is not an attempt: today the one
such kind is the lost-record marker (see **Checking for lost records** below),
whose keys are `dropped`, `reason`, `timestamp`, `process_id`,
`format_version` and `llmkit_version`, in that order, with the same growth
rules. A reader that pairs index lines with YAML files, or groups them by
`call_id`, selects the lines that have `file` first, and skips any kind it does
not know.

Three more keys help a reader without opening the record. `error_type` is the
exception class at the start of `error` (`null` on a clean attempt), in the
YAML body and on the index line, so failures can be counted by kind. The index
line's `error` is cut at `INDEX_ERROR_MAX_CHARS` (500) characters and then ends
with `[truncated; the full error is in the YAML file]`; the YAML body keeps the
whole text, which can embed a provider's traceback. `prompt_tokens`,
`completion_tokens` and `total_tokens` on the index line are flat copies of the
YAML's `usage`, so a token sum is one scan. `process_id`, `<pid>-<random>`,
names the process that wrote the record, so records of processes sharing one
folder can be told apart even when no `run_id` was set. Multi-line text
(prompts, answers, tracebacks) is written as a YAML literal block, line for
line, and no long line is folded, so a phrase from a prompt can be found with
`grep`; `yaml.safe_load` returns the same strings either way.

`approximate_cost` is LiteLLM's estimate of what the attempt cost, for budget visibility — **not** a billing figure. It covers every completion the attempt was charged for, including one that was truncated, filtered or provider-failed, and on a structured attempt it is the sum over the first ask and its repair re-asks. It is `None` when pricing is unavailable or no completion arrived (a transport failure before any response, an abandoned stream), and `0.0` on a cache hit. `call_id` is one id per *logical* call and `attempt` the 1-based attempt within it, so the N records a retried call produces join on `call_id` — whether llmkit retried it or your own `with_retries` loop re-ran it (each pass rejoins the call it belongs to, matched by `feature`/`label`; a call from another task never joins).

`duration_ms` includes the attempt's own `queue_wait_ms`, the time it spent waiting for llmkit's rate limiter. Calls you make between chunks cannot overwrite that wait. It is `0.0` when the limiter is disabled and `None` on a cache hit or an attempt that never acquired a slot. Check for null before subtracting it. The remaining time can include hooks, schema repairs and time your code spends between stream pulls. A completed tool stream stops the clock when llmkit assembles the final `ToolCallResult`, before your code runs the tools. Text streams and incomplete tool turns measure through exhaustion, close or failure.

`first_chunk_ms` is, for a streamed attempt, the time from the attempt's start to the first frame of any kind the provider sent, a role-only or reasoning frame included. It is measured like `duration_ms`, so it includes `queue_wait_ms`, and `first_chunk_ms - queue_wait_ms` is the provider's own time to first chunk. A stream that waited 100 seconds and then streamed for 2 reads `first_chunk_ms` near 100000 against a `duration_ms` near 102000. It is `null` on every buffered call, on a cache hit, and on a streamed attempt that received nothing, which is how a stream cut off before its first chunk reads. `temperature` is the same kind of field: a call that sent no temperature (the default, `temperature=None`, or a value the model refused and llmkit omitted) records as `null`, so a typed custom sink reading `record.temperature` must handle `None` (a `float` format spec, for instance, will raise). `tools`, `tool_calls`, and `usage` are always present. The tool lanes fill `tools` with the offered tools and `tool_calls` with the calls whose arguments parsed (a call with malformed arguments is listed under `response.invalid_calls` instead), and every other call writes `null`. On a structured call `response` is your schema's `model_dump()`, the values after validation, not the text the model sent: an alias or a validator that transforms its input makes the two differ, and `requests` does not hold the accepted answer's text either. `usage` carries `prompt_tokens`, `completion_tokens`, `total_tokens`, `cache_write_tokens` and `cached_read_tokens` as delivered by LiteLLM (each `null` when absent from normalized usage) on every lane: it is filled on each successful provider attempt (a cache hit spent no tokens and writes `null`), on a structured or text attempt whose result your `on_result` hook rejected, on a structured attempt whose answer failed validation (the tokens of the answer and of instructor's in-call repair re-asks, which are also debited to the TPM limit), and on any truncated, filtered or provider-failed attempt that reported usage; attempts that failed before a response arrived write `null`. A completed response without reported counts writes a mapping of null counts. Both streams, `text_llm_call_stream` and `tool_llm_call_stream` (and their sync forms), ask the provider for usage and fill it on every attempt that runs out, completed, truncated, filtered or failed; an abandoned stream writes `null`. The text stream's usage is measured on Google's Agent Platform, Anthropic, OpenAI, OpenRouter, Google AI Studio, DeepSeek, Cerebras, Moonshot, Alibaba and Ollama; the Bedrock measurement is still outstanding. At stream end, `approximate_cost` uses a provider-reported cost or LiteLLM's calculator over the reported token counts, including cached-token details. Unmapped models and nonlocal zero-price table placeholders record `null`; local Ollama streams record `0.0`. Pricing failures never fail the stream. `output_limit`, `partial_text` and `native_finish_reason` are always present too. `output_limit` is `null` except on a truncation in any lane, when it holds the completion's `finish_reason`, `prompt_tokens`, `completion_tokens`, `total_tokens` and `reasoning_tokens` (each `null` when not reported). `partial_text` holds unfinished, filtered or failed text, and on an attempt whose answer failed validation, the rejected answer: the structured or compose answer text, or a rejected tool round's raw arguments, joined with a newline between calls (an argument string is kept verbatim, so one that itself spans lines does too). Buffered failures keep `response=null`, while streamed failures retain the transcript already delivered: a failed text stream's `response` is the text your code received (`''` when none arrived), so on a stream `response: ''` with an `error` means the failure came before any text. `partial_text` repeats that transcript only for a truncated or filtered stream; after a transport error or a timeout mid-stream it is `null`, and `response` is where the delivered text is. `completion_tokens` may include reasoning tokens absent from the partial text, and `reasoning_tokens=0` can mean the provider did not break them out. `finish_reason` holds LiteLLM's mapped reason (`stop`, `length`, `tool_calls`, `content_filter`, ...) of the attempt's last completion on every lane, wherever one arrived: a clean answer, a truncated, filtered or provider-failed one, and one that failed validation or your `on_result` hook. It is `null` when none arrived: a degenerate response with no choices, an attempt that failed before a response, an abandoned stream and a cache hit. So an `ok` record with `finish_reason: null`, or with a reason the call did not expect (`tool_calls` on a text call), is an answer the provider did not finish normally. `native_finish_reason` holds the provider's original reason wherever LiteLLM delivered it; `null` does not prove the provider omitted it. These fields stay outside `index.jsonl`: find failed attempts there by `error`, and the attempt that ended a failed call by a `retry` that starts with `final:`, then open their YAML files. Truncation diagnostics are also on `OutputLimitError.diagnostics`; failed or filtered text and reasons are on `FinishReasonError`. Both errors carry the attempt's `usage` and `approximate_cost`. After a structured repair, `output_limit` describes the truncated send alone, while `usage` and `approximate_cost` total the attempt. `cache_hit` is `true` when the [response cache](#response-cache) supplied the attempt's answer instead of a provider, and `source_call_id` then names the paid call whose stored answer it read (`null` otherwise); `index.jsonl` carries `cache_hit` but not `source_call_id`. A stored answer your `on_result` hook rejects is such an attempt too: an `ERROR` record with `cache_hit: true` and `retry: retrying`, whose `error` is the exception your hook raised, followed by the live attempt numbered after it. `transport` is `provider` for an attempt a real provider answered and `fake` when an [`llmkit.testing`](#testing-your-app-with-a-fake-transport) fake was installed, cache hits included, so a test run's records never pass for provider calls in a shared folder; it is in the YAML body after `provider` and on the `index.jsonl` line. `run_id` is the *outer* scope `call_id` does not give you — see below — and is `null` unless you set one.

`questions` holds the questions a [decision call](#decision-calls) asked, as a
list in question order, each with its `type` (`predicate`, `choice` or
`score`), `name`, `instructions`, and its `choices` or `levels`; an optional
description appears only when set. It is the last key of the YAML body and is
not on the `index.jsonl` line. It is `null` on every chat call. A decision
record's `schema` is `decision`, its `prompt` is the input text, and its
`response` maps each answered question's name to its answer. The key was added
under the growth rules above, so `format_version` stays `1`.

`error` is `"<ExceptionType>: <message>"` for a failed attempt (the bare type name when the exception has no message) and `null` for a clean one. A cancellation that reaches a buffered call, stream attempt or cache replay records `CancelledError`, including any message. For example, your own `asyncio.timeout` can cancel a stream while you await the next item. Closing an incomplete stream between items records `STREAM_ABANDONED_ERROR`, even if your task was cancelled while processing a chunk and cleanup closed the stream. Both paths keep the transcript already delivered.

A `KeyboardInterrupt` or `SystemExit` raised inside a streamed attempt, or inside a streamed cache-hit replay, is recorded in the same `error` format, for example `KeyboardInterrupt`, and then raised to you. When your schema's `model_dump()` raises (a custom serializer), the structured or compose answer is still returned and `response` records `{unserializable: <TypeName>, repr: <the first 500 characters of repr()>}` for your schema instance on both lanes (without `repr` when `repr()` raises too) and a warning is logged, so an answer that existed never reads as `null`. An attempt cut off by its [`timeout`](#per-request-timeout) records `TimeoutError: no provider response within <n>s` on every lane (a structured attempt raises it inside instructor's `InstructorRetryException`, but its record names the `TimeoutError` itself, as it does any transport error).

The optional `TokenUsage.cache_write_tokens` and `TokenUsage.cached_read_tokens`
fields also reach `LLMCallRecord.usage` and its YAML representation on every call
lane. They are aggregate counts of input tokens written to and read from the
provider's prompt cache, distinct from llmkit's own response cache. A local
response-cache hit keeps `usage=None`; usage remains outside `index.jsonl`.
Existing three-argument `TokenUsage(prompt_tokens, completion_tokens,
total_tokens)` construction remains valid, with both new fields defaulting to
`None`.

A count is `None` when no valid count reaches llmkit in LiteLLM's normalized
usage. Zero is retained, including zeros LiteLLM synthesizes when a provider
omits a raw field. For example, LiteLLM 1.113.1's Anthropic adapter produces
identical normalized usage for omitted cache counters and explicit zeros;
llmkit cannot reconstruct that distinction. Aliases for the same cache count
are read once, never added together. For structured repair attempts, cache
counts sum the reported values across the same returned completions as the
ordinary usage totals; a counter stays `None` if no completion reported it.
A partial sum does not estimate missing counts.

Interpret the counts against the **normalized `prompt_tokens` in the same
record**, not a raw provider input count. The following describes the shipped
routes and the source-inspected normalization in LiteLLM 1.108.0 (the former
floor) and 1.113.1; it does not establish that every
model reports every counter or that a request used caching. Custom endpoints
and partner-model routes can have different reporting conventions.

| Provider | Cache counts relative to the normalized prompt total |
|---|---|
| OpenAI | The Chat Completions input-detail read/write counts are inside `prompt_tokens`; do not add them to it. |
| Moonshot | OpenAI-compatible input-detail counts are inside `prompt_tokens`; the supplied total is retained. |
| DeepSeek | `prompt_cache_hit_tokens` becomes the cached-read count inside `prompt_tokens`; no write count is inferred from cache misses. |
| Anthropic | LiteLLM adds the raw cache-read and cache-creation counts to raw `input_tokens`, so both are already inside normalized `prompt_tokens`. |
| Bedrock | The Converse adapter adds cache-read and cache-write counts to raw `inputTokens`; both are inside normalized `prompt_tokens`. Other model-specific routes depend on their adapter. |
| Google AI Studio | `cachedContentTokenCount` supplies reads within `promptTokenCount`. Cache-creation tokens, if supplied by LiteLLM's cache handling, are added to its normalized prompt total and are already included there. |
| Vertex AI | Gemini uses the same normalization as Google AI Studio. Anthropic partner models use Anthropic normalization; other partner-model routes depend on their adapter. |
| OpenRouter | Uses the gateway's OpenAI-compatible input-detail counts within its supplied prompt total; llmkit does not reinterpret the upstream model's raw usage. |
| Alibaba (QwenCloud) | Uses OpenAI-compatible input-detail counts within the supplied prompt total; llmkit does not add them again. |
| Cerebras | Uses the OpenAI-compatible input-detail convention if supplied. Missing cache details stay unavailable; llmkit does not infer cache activity from the prompt total. |
| Ollama | The native chat adapter reports prompt evaluation counts without cache read/write details; the cache counters are unavailable. |

These fields do not price a call or provide a complete billing breakdown.
Retention-duration splits, storage charges and other pricing inputs are not
included, so aggregate writes and reads alone may be insufficient to calculate
charges. Existing prompt/completion/total counts, token-rate debiting and
reasoning diagnostics retain their meanings.

`requested_service_tier` and `served_service_tier` are always present, in the YAML body and on the `index.jsonl` line. The requested tier is the call's [`service_tier`](#service-tier) setting as you wrote it, after the call keyword, `LLMCallOptions` and the provider's configured default are resolved, and `null` when no tier applies or the attempt failed before reaching the transport. It is what you asked for, not the request llmkit built from it: a provider may translate it (Anthropic sends `"default"` as `standard_only` and `"priority"` as fast mode). A tier a route cannot honour never reaches the record, because the call is refused before it is logged. The served tier is what the provider reported serving on the attempt's last response, or on the last stream frame that reported one, as LiteLLM delivered it and unmapped by llmkit: the response's `service_tier`, else its usage block's `service_tier`, else Google's `trafficType` (`ON_DEMAND` and the like). From LiteLLM 1.112.0, LiteLLM maps a Gemini `trafficType` to a top-level `service_tier` itself, so a Vertex record reads `default`, `priority` or `flex`; below it, the raw traffic type. When llmkit sent Anthropic fast mode, the usage block's `speed` comes first, `fast` or `standard`, because the same response also reports Anthropic's capacity tier (`standard`), which does not say whether fast mode was served. A failed attempt that received a response records it too. `null` means no tier reached llmkit, never that the requested tier was served, so a silent response is distinguishable from one that confirmed the tier you asked for. The two compare only where the provider answers in the request's vocabulary: Google's raw traffic type, recorded below LiteLLM 1.112.0, never equals a requested tier name, an Anthropic fast-mode call records `priority` requested and `fast` served, and an Anthropic `"default"` call is reported as `standard`. llmkit does not map these values back, so the scan below flags such calls even when the provider served what you asked for. Request settings otherwise stay out of the index; the requested tier is there as the served tier's comparison key, so one scan finds every attempt that did not confirm the tier it asked for.

Run these Bash examples in the log directory. Define `index_lines` once to read both `index.jsonl` (when present) and the timestamped generations. Immediately after rotation even the newest attempt is in a generation. Other files such as `index-notes.jsonl` are ignored.

```bash
index_lines() {
  local f pattern='^index(-[0-9]{4}(-[0-9]{2}){2}T([0-9]{2}-){3}[0-9]{6})?[.]jsonl$'
  for f in index*.jsonl; do
    if [[ -f $f && $f =~ $pattern ]]; then cat "$f"; fi
  done
}
index_lines | jq 'select(.requested_service_tier != null and .served_service_tier != .requested_service_tier)'
```

Whether a served tier arrives depends on the route and the LiteLLM version. Measured offline, through LiteLLM's own OpenAI handler and stream processing with synthetic OpenAI-shaped responses, at LiteLLM 1.109.1 and at the then-floor 1.104.0: a buffered response's `service_tier` reaches the record, and so does a stream whose frames each carry `service_tier`; a stream that reports it only on its final usage frame records `null` at both versions. LiteLLM's Gemini transform keeps Google's `trafficType`, and sets a top-level `service_tier` from the `x-gemini-service-tier` response header (lower-cased, with `standard` sent as `default`), at both versions; that path is read from LiteLLM's source, not measured. From LiteLLM 1.112.0 the same transform also maps `trafficType` to that top-level `service_tier` when the header is absent (`ON_DEMAND_PRIORITY` to `priority`, `ON_DEMAND_FLEX`, `FLEX` and `BATCH` to `flex`, anything else to `default`); measured live on Vertex on 2026-12-15 at LiteLLM 1.113.5, buffered for `priority`, `flex` and `default` and streamed for `priority` and `default`. Against live providers on 2026-11-17, at LiteLLM 1.109.1, with buffered requests, first through LiteLLM directly and then through llmkit's `text_llm_call` in the live suite: OpenAI, OpenRouter, Google AI Studio, Bedrock and Anthropic reported a served tier (Anthropic's usage block also reporting `speed`), and DeepSeek reported none; streams were not measured live. The per-provider results are under [Service tier](#service-tier).

### Grouping calls by run

`call_id` joins the attempts of one logical call. It cannot tell you which calls belonged to one **run** — an eval sweep, a rehearsal, an incident replay — and neither can the timestamp, because a time window stops discriminating the moment two runs overlap. Set a `run_id` and every record carries it, in its YAML body and on its `index.jsonl` line, so one shared log directory stays filterable:

```bash
# Use the index_lines function above.
index_lines | jq 'select(.run_id == "nightly-eval-2026-06-05")'
```

Precedence is **`run_scope` → `set_run_id` → `LLMKIT_RUN_ID`**. A scope overrides the process default while it is active:

```python
import llmkit

llmkit.set_run_id("nightly-eval-2026-06-05")   # process-wide, until cleared with None

with llmkit.run_scope("tuner-session-7"):      # scoped to the block
    ...

llmkit.get_run_id()                            # what's in force right now
```

…and `LLMKIT_RUN_ID` in the environment, which needs no code change at all:

```bash
LLMKIT_RUN_ID=nightly-eval-2026-06-05 python -m your_eval_sweep
```

The environment variable is the lowest layer, so an explicit `set_run_id` or `run_scope` overrides it; a blank one counts as unset. A blank *programmatic* value raises instead — pass `None` to mean "no run id". With nothing set, `run_id` is `null` and the rest of each record is unchanged.

A stream resolves `run_id` at the start of **each attempt**, including retries, or when a cached replay begins. That value stays with the attempt through completion or close, even if it was `null` and you later enter a scope or change a process or environment default. Async streams start on the first pull. Sync streams use the context copied at creation and resolve defaults when the attempt or replay starts. Buffered calls resolve `run_id` when building the record.

Which of the two programmatic setters you want depends on your concurrency, because they fail in opposite directions. `run_scope` is context-scoped: it survives the sync bridge (a `*_sync` call runs on llmkit's persistent loop inside a copy of your context, which a sync stream takes when you create it), but a `threading.Thread` you start yourself gets a *fresh* context and will not see it. `set_run_id` is a process global — visible from every thread and every loop, but a single value, so it cannot express two runs overlapping in one process. Use `set_run_id` for "this process is one run" (including a thread-pool fan-out), `run_scope` for a host driving several runs at once.

`run_id` and `LLMKIT_LOG_DIR` are independent and compose freely — but tagging is what lets you keep *one* greppable history instead of walking N per-run directories.

### Where the logs go

The default directory is resolved **lazily at the first write** and then frozen for the sink's lifetime (a mid-run `chdir` can't split logs):

1. `LLMKIT_LOG_DIR`, when set (an empty or whitespace-only value counts as unset);
2. `data/llm-logs/` under the nearest ancestor of the current directory carrying a `pyproject.toml` or `.git` (nearest wins). There the sink seeds a `.gitignore` containing `*` when the directory has none, whoever created the directory: once per sink when it first writes to an existing directory, and every time it creates the directory. The seed keeps the records out of commits. It never overwrites an existing `.gitignore`, it does not untrack files already committed, and it is best effort: forced staging still works. An `LLMKIT_LOG_DIR` or explicit directory is never seeded;
3. otherwise a per-user state directory (`$XDG_STATE_HOME/llmkit/llm-logs` on Linux, `~/Library/Logs/llmkit` on macOS, `%LOCALAPPDATA%\llmkit\logs` on Windows) — never a CWD-relative path.

**If the project folder cannot hold files, the sink falls back to the per-user directory.** When step 2 chose the folder and it cannot be used — a file named `data` or `data/llm-logs` is in the way, the project is read-only, or a symlink there is broken or loops — the default sink writes to the per-user state directory of step 3 instead of losing every record. A current directory deleted under the process counts too: no project can be found from it, so `default_log_dir()` and the sink both answer with the per-user directory. Either way the sink logs one WARNING on the `llmkit.logging` logger naming the project folder it could not use (or saying the current directory is unavailable), the per-user directory it is writing to, and `LLMKIT_LOG_DIR` as the way to choose a location, and counts the move once in `get_logging_health()` (under [Write your own `LogSink`](#write-your-own-logsink)) as `degraded`, with `last_failure.stage == "location"`. No `.gitignore` is seeded there. Only errors that mean the location can never hold the process's files trigger the move (permission denied, read-only filesystem, not a directory, no such path, a symlink loop), and only while creating the folder or opening the first record's file; a full disk, a quota, too many open files or any other error is reported as a failed write, as before. The move happens only before the sink's first successful write: once a record is in the project folder, that folder is kept for the sink's lifetime and a later failure is reported, not relocated. A sink that moved stays moved. `LLMKIT_LOG_DIR` and an explicit `log_dir=` are your choice and never move: an unusable one fails visibly. Each new `LocalYamlLogSink()` resolves afresh, so it can fall back, and warn, again.

The first successful write logs one INFO line on the `llmkit.logging` logger naming the directory as the sink froze it (absolute, symlinks left as they are), the retention, and how to turn logging off (`LLMKIT_LOG=off` only for the default sink; a sink you set up in code says the variable does not disable it). Python's default logging setup shows only WARNING and above, so a program that configures no logging never sees that line. Two helpers answer the question instead. `default_log_dir()` computes the answer from the current environment and working directory each time you call it: it tells you where a run started from here would write. `get_log_sink().log_dir`, on the default sink, is the directory the running sink actually uses (reading it before the first write resolves and freezes it, as the first write would). They differ after a `chdir` or a change to `LLMKIT_LOG_DIR`, and after a fallback: `default_log_dir()` keeps naming the project folder that could not be used, while `get_log_sink().log_dir` names the per-user directory the sink moved to. A read of `get_log_sink().log_dir` made before the first successful write can therefore change once, when that write falls back. An explicit `LocalYamlLogSink(log_dir=Path(...))` — a `pathlib.Path`; a plain string raises `TypeError` — is used as given, made absolute at construction so that a *relative* path (or a relative `LLMKIT_LOG_DIR`) names one directory for the sink's lifetime instead of following the process around. Pass `configure_llm_logging(None)` to disable logging entirely, or set `LLMKIT_LOG=off` (see [Environment switches](#environment-switches)).

Because the project root is found by walking up from the current directory, three setups put records somewhere you might not expect:

- **A home directory that is itself a git repository** (a dotfiles checkout) is the project root of every script run beneath it that has no nearer marker, so all of them log to `~/data/llm-logs/`.
- **The launch directory decides.** The same program started from inside its project and from somewhere else logs to two different places: the project's `data/llm-logs/`, or another tree's, or the per-user directory.
- **Nested projects split the tree.** Any nearer `pyproject.toml` or `.git` wins, including a git submodule or worktree, whose `.git` is a file: a submodule logs to its own `data/llm-logs/`, not the superproject's.

In each case, name the directory yourself: set `LLMKIT_LOG_DIR`, or pass `log_dir=` to the sink you install.

### Environment switches

Two environment variables change the default sink without a code change. Both are read once, never at import, so setting them after `import llmkit` but before the first call still works; both count an empty or whitespace-only value as unset; and an explicit setting in code always wins over them. Their names are exported as `llmkit.logging.LOG_ENV_VAR` and `llmkit.logging.LOG_RETENTION_ENV_VAR`.

- **`LLMKIT_LOG`** switches the import-time default sink off or explicitly on. The value is trimmed and case-insensitive: `off`, `0`, `false` or `no` turn logging off; `on`, `1`, `true` or `yes` leave it on. It is read at the first call that logs, or at the first `get_log_sink()` or `get_logging_health()`, whichever comes first, and that answer holds for the rest of the process. Off is the same as `configure_llm_logging(None)`: nothing is written, no directory is created, and `get_logging_health().sink` is `"disabled"`. Any other value also turns logging off, with one WARNING naming the value, because a prompt written to disk cannot be taken back. A `configure_llm_logging(...)` call, made before or after, wins: once it has run, `LLMKIT_LOG` is never read.
- **`LLMKIT_LOG_RETENTION_DAYS`** sets the age bound of every `LocalYamlLogSink` built without `retention_days`: a whole number of days, 1 or more, or `forever` (any case) to keep every file. Each such sink reads it at its first write, or at the first read of its `retention_days`. Any other value, `0` included, disables age rotation and deletion for that sink while leaving size rotation enabled if configured, logs one WARNING per process, and counts one `housekeeping` entry in `get_logging_health().degraded` at the sink's next successful write; it never fails a call. An explicit `retention_days=`, `None` included, or an assignment to `sink.retention_days` wins over it. See [Retention](#retention-bounded-by-default).

A `.env` file counts too when it is in the environment by the time the variable is read: LiteLLM loads one with `python-dotenv` when it is first imported, which llmkit does at the first call, before that call's record is written. LiteLLM decides which `.env` it finds and whether it loads one at all.

On POSIX, the sink creates the leaf log directory with mode `0o700` and new log files with mode `0o600`. Intermediate directories and pre-existing files are outside that creation-mode guarantee. Existing directory permissions are preserved, but sharing a directory alone does not give other users read access to new log files; shared access requires separate file-permission management.

### Retention: bounded by default

By default the sink prunes per-call YAML files and rotated index generations older than **30 days**, measured from each file's last modification. After appending a line, housekeeping rotates the entire `index.jsonl` to `index-{timestamp}.jsonl` when the oldest valid call start is at least **24 hours** old or the file exceeds **50 MiB**. The next append creates a new active file.

With regular successful housekeeping the oldest lines, including any provider error excerpts, typically survive for the retention period plus about one day (**31 days** by default). A line can outlive its YAML. Both rotation and deletion depend on successful writes and run at most once an hour per sink, off the event loop. After a long pause, the next append refreshes the index's modification time before rotation, so even very old lines can survive another full retention period. Concurrent writers can extend that time too. Inactivity or cleanup failures can leave files indefinitely. Arrange your own cleanup if you need a fixed deletion deadline.

The daily interval stays the same for any positive `retention_days`. `LLMKIT_LOG_RETENTION_DAYS` sets the retention period unless overridden in code (see [Environment switches](#environment-switches)). **`max_index_bytes=None` now disables only size rotation.** Use `retention_days=None` to disable both age rotation and deletion. Set both to `None` to skip housekeeping entirely.

The per-user directory is shared: every process that runs outside a project writes there, and so does every project whose folder [fell back](#where-the-logs-go) to it. They share one `index.jsonl`, and each sink prunes the whole directory by its own bound, so the shortest retention among them applies to all of their files.

**The shared-index guarantees are POSIX-only.** On POSIX, processes appending to one `index.jsonl` at the same moment never mix or drop lines, and rotation proceeds while another writer has the index open. Neither holds on Windows, measured on CI with Python 3.13. Four processes writing 240 records at once left the index one line short, with a blank line where the overwritten one had been; every per-call YAML file was still written whole, so the YAML files are the complete record and a reader of the index should skip blank lines. Rotation is refused while another process has the index open: the sink reports it as a housekeeping failure (counted `degraded` in `get_logging_health()`), keeps the index intact and tries again at the next hourly pass. Where the index must be complete on Windows, give each process its own `log_dir`.

What 30 days costs, measured with the test fake: a short call's YAML is about 2.5 to 3.3 KB, a failed attempt about 3 KB and a structured answer that needed one repair about 4.9 KB, plus an `index.jsonl` line of about 0.5 to 0.7 KB. At 1,000 calls a day that is roughly 90 MB of YAML over 30 days, more on a filesystem that allocates 4 KiB per file. Inline images are stored verbatim by default, at least twice per attempt, so they dominate: a 1 MB image makes a record of about 2.7 MB, and about 4 MB when a repair re-sends it. With `max_inline_blob_bytes` set below the image's size, the same record is a few kilobytes (see [Limiting inline images and files](#limiting-inline-images-and-files-max_inline_blob_bytes)).

```python
LocalYamlLogSink(retention_days=None)                     # size rotation only, keep every file
LocalYamlLogSink(retention_days=7, max_index_bytes=None)  # daily rotation, seven-day retention
LocalYamlLogSink(retention_days=None, max_index_bytes=None)  # no housekeeping
LocalYamlLogSink(retention_days=0)                     # ValueError — see below
LocalYamlLogSink(max_inline_blob_bytes=64 * 1024)      # also elide inline files over 64 KiB
```

`max_inline_blob_bytes` is not a growth bound like the other two: it changes what a record holds, so it is fixed at construction and has no attribute to assign later.

**Pruning deletes only file names llmkit generates.** A file in `log_dir` is aged out only when its whole name has one of the shapes the sink writes: a per-call record, `{timestamp}_{feature}_{label}_{uuid8}.yaml`; a rotated index generation, `index-{timestamp}.jsonl`; or the hidden `.{record}.part` temporary file a record is written under before it is published under its `*.yaml` name, so that a write cut short (a killed process, an interrupted exit) leaves a `.part` file rather than a truncated `*.yaml` that `head -1` would read as `# ok`. The timestamp is the 26-character `2026-06-01T12-00-00-000000` form. Any other file there — a project's `docker-compose.yaml`, an `index-notes.jsonl`, your own cross-reference `trace_*.yaml` — is never pruned, whatever its age, so if you keep files beside the logs, their cleanup is yours. Matching is by name, not by a record of what the sink wrote: a foreign file whose entire name has the generated shape is indistinguishable from a record and is pruned like one. Records written before v0.2.0, which had no `_{uuid8}` suffix, are not matched either. The sink rotates the active index before its lines can age out and always keeps the reader's guide, `README.md`.

Each bound takes a **positive non-bool integer** or `None`; invalid values, including floats, booleans, `0` and negatives, raise `ValueError` at construction before sink state is initialized. The bounds remain assignable after construction: assigning `retention_days` is validated the same way and wins over `LLMKIT_LOG_RETENTION_DAYS`, while `max_index_bytes` is a plain attribute that is not checked again. `0` is rejected rather than quietly interpreted because it has two opposite plausible meanings — "keep nothing" (`logrotate`'s `rotate 0`) and "no limit" (many SaaS retention settings) — and the destructive reading is what the mechanics would actually do: the prune cutoff would be *now*, so the first write would delete every log in the directory, including the file it had just written and whose path it returns. `None` is the only opt-out, for both bounds.

Managed call logging sends sink I/O to one dedicated daemon thread, including cancelled and abandoned streams. Calls wait at most 100 ms for delivery by default. Cancelled and abandoned streams capture and submit without waiting. See the delivery policy below.

### Capturing call records

Every call function (`structured_llm_call`, `structured_llm_call_sync`, `text_llm_call`, `text_llm_call_sync`, `text_llm_call_stream`, `text_llm_call_stream_sync`, `tool_llm_call`, `tool_llm_call_sync`, `tool_llm_call_stream`, `tool_llm_call_stream_sync`, `decision_llm_call`, and `decision_llm_call_sync`) builds an `LLMCallRecord` and submits it for managed delivery to the configured log sink. A higher-level orchestrator that needs to cross-reference those calls — to total approximate cost, attribute spend per feature, or weave per-call traces — has two additive capture primitives, neither of which requires authoring a sink.

**`capture_llm_records()` — records (cost / metadata).** Wrap a scope to receive the `LLMCallRecord` for every call made inside it. Each record carries `approximate_cost` (a best-effort USD estimate, `None` when the provider doesn't report it), the resolved `model`/`provider`, `duration_ms`, `error`, and the rest — so a host gets cost and metadata without writing a custom sink. Capture is sink-independent: it works even with logging disabled (`configure_llm_logging(None)`), and crosses the `run_sync` sync bridge, so `structured_llm_call_sync` is captured exactly like the async path. One record is appended per attempt (retries each produce their own), before admission and before the call returns or propagates an error. Full or unavailable delivery preserves record capture. Delivery workers never append to these capture lists after return.

```python
from llmkit import capture_llm_records, structured_llm_call

with capture_llm_records() as records:
    result = await structured_llm_call(prompt, MySchema, feature="extraction")

total_cost = sum(r.approximate_cost or 0.0 for r in records)
for record in records:
    print(record.prompt)                 # original input, unchanged by repairs
    for request in record.requests:
        print(request["repair"], request["settings"]["model"], request["messages"])
```

Each captured record's prompt, offered tool schemas and request history are
independent of the call's private baseline and transport working data. The
record is a frozen dataclass with mutable nested data: editing that data cannot
change later retries, but does change your captured record. Keeping many
records retains their full histories in memory; capture does not impose a
payload or buffer-size limit.

**`capture_llm_log_paths()` — file paths.** Wrap a scope to receive paths whose sink completion the caller observes within its delivery wait. The default `LocalYamlLogSink` and custom sinks exposing `write_returning_path` can supply paths. A timeout, cancellation, zero wait or abandoned-stream submission promises no captured path, and late completion never appends one. With logging disabled or a sink without path support, the list stays empty. Use `capture_llm_records()` for sink-independent cost/metadata.

```python
from llmkit import capture_llm_log_paths, structured_llm_call

with capture_llm_log_paths() as paths:
    result = await structured_llm_call(prompt, MySchema, feature="extraction")
# paths contains only paths observed before this call returned; it may be empty.
```

### Redacting records: `transform`

`LocalYamlLogSink(transform=...)` takes a function that receives each record before it is written and returns the record to write, or `None` to skip it. Return a new record with `dataclasses.replace`; do not change the one you receive, which is the same object `capture_llm_records()` hands back. The prompt is not the only copy of the conversation: `requests` repeats the messages each dispatch sent, and `response`, `partial_text`, `tool_calls` and `error` can quote it too.

```python
import dataclasses
from llmkit import LLMCallRecord, LocalYamlLogSink, configure_llm_logging

def redact(record: LLMCallRecord) -> LLMCallRecord | None:
    if record.feature == "medical-intake":
        return None  # write nothing for this feature
    return dataclasses.replace(
        record,
        prompt="[redacted]",
        requests=[],
        response="[redacted]",
        partial_text=None,
        tool_calls=None,
        # "Type: message" -> "Type": the message can quote the prompt.
        error=record.error and record.error.split(":", 1)[0],
    )

configure_llm_logging(LocalYamlLogSink(transform=redact))
```

The transform is part of the sink, so it applies to every write through it: managed calls, `write_llm_log()` and `capture.record_call()`, and the sink's own write methods. The file name, summary header, YAML body and `index.jsonl` line all come from the record it returns, and a [blob limit](#limiting-inline-images-and-files-max_inline_blob_bytes) applies after it, to that record. Because it is a sink you configure in code, `LLMKIT_LOG` no longer turns it off. Logging health keeps counting it as `builtin`, and `capture_llm_log_paths()` keeps returning the written paths.

- **What callers see.** `capture_llm_records()` returns the original, unredacted record.
- **A skip.** Returning `None` writes no file and no index line, returns no path, and counts in `get_logging_health().skipped`, nowhere else. Nothing is logged, and no [lost-record marker](#write-your-own-logsink) is written for it: a skip is a choice, not a loss.
- **A failure.** A transform that raises an `Exception`, or returns something that is neither a record nor `None`, writes nothing: the untransformed record never reaches disk. The record counts as `failed` at the `transform` stage. The warning names the exception type and where it was raised, but never its message or traceback, which may quote the data being redacted. The first failure of each exception type warns; repeats are logged at DEBUG until a transform succeeds. `last_failure.error` holds the type name alone.
- **Identifiers.** A transform can change `feature` and `label`, and the file name, header and index line then use its values. A failed transform has no result, so its warning and `last_failure` name the record by the values the caller passed. Treat both as identifiers and keep sensitive data out of them.
- **Constraints.** The transform must be synchronous; a non-callable or an `async` function is rejected with `TypeError` at construction. It runs on the thread doing the write, the delivery worker for a managed call, so a slow transform can push a write past the [delivery wait](#capturing-call-records) and leave `capture_llm_log_paths()` without that path.

A sink that wraps `LocalYamlLogSink` to filter records still works, but it is a custom sink: health counts its records as handoffs and captures no paths.

### Limiting inline images and files: `max_inline_blob_bytes`

An inline image or file is a `data:` URL holding the whole file in base64, and a record keeps it verbatim in the prompt and again in each `requests` entry. `LocalYamlLogSink(max_inline_blob_bytes=n)` writes a short marker in place of every such URL whose decoded payload is larger than `n` bytes. It is off by default (`None`), because a record that no longer holds the bytes sent no longer shows exactly what was sent.

```python
from llmkit import LocalYamlLogSink, configure_llm_logging

configure_llm_logging(LocalYamlLogSink(max_inline_blob_bytes=64 * 1024))
```

A 1 MB PNG in a user message is then written, in the prompt and in every request, as

```text
data:image/png;llmkit-elided,bytes=1048576,sha256=<64 lowercase hex digits>
```

The marker keeps the `data:` prefix and the media type, parameters included, so the content part keeps its shape. `bytes` is the decoded length and `sha256` the hash of the decoded bytes, so you can match a marker to the file it stands for (`sha256sum photo.png`). The reader's guide the sink seeds in a new log folder explains the marker too. A marker is never elided again.

- **What counts.** A string that is, in its entirety, `data:<media type>;base64,<payload>`, whose payload decodes as strict base64 to more than `n` bytes. A payload exactly `n` bytes long is kept.
- **Where.** `prompt`, `response`, `tool_calls` and the `messages` of each `requests` entry. `error`, `partial_text`, `tools` and `requests[].settings` are written as they are, even when their text quotes a `data:` URL.
- **What is kept unchanged.** A `data:` URL whose header (the text before the first comma) does not end in `;base64`, that has no comma, or whose payload does not decode as strict base64; one whose `data:` or `;base64` is not lowercase; base64 without a `data:` prefix, such as an `input_audio` part's `data`; and a `data:` URL inside a longer string. These are known gaps, not errors: the write never fails because of them.
- **Order.** A `transform` runs first and sees the original record; the limit then applies to the record it returns. Neither changes what `capture_llm_records()` returns, which keeps the original bytes.
- **Validation.** `n` must be a positive non-bool integer; `0`, negatives, floats and booleans raise `ValueError` at construction. It is fixed there, with no attribute to change later.

### Write your own `LogSink`

`LogSink` is a `Protocol` with a single, file-agnostic method:

```python
class LogSink(Protocol):
    def write(self, record: LLMCallRecord) -> None: ...
```

A custom sink (a database, a metrics pipe, an in-memory buffer) is a one-method object that returns nothing; accepted records (`LLMCallRecord`, a frozen dataclass) are handed to it by the delivery worker, and ordinary exceptions from writes are caught. To send records somewhere other than local YAML — a database, an HTTP collector, structured stdout — implement `write` and register it:

```python
import json
import sys
from llmkit import LLMCallRecord, configure_llm_logging

class StructuredStdoutSink:
    def write(self, record: LLMCallRecord) -> None:
        print(
            json.dumps({
                "feature": record.feature,
                "label": record.label,
                "model": record.model,
                "provider": record.provider,
                "schema": record.schema,
                "duration_ms": record.duration_ms,
                "approximate_cost": record.approximate_cost,
                "error": record.error,
            }),
            file=sys.stdout,
            flush=True,
        )

configure_llm_logging(StructuredStdoutSink())   # pass None to disable logging entirely
```

This example writes one JSON line directly to stdout and needs no Python
logging handlers or formatter. The host owns collecting that output.

Ordinary sink exceptions do not fail the LLM call, and llmkit does not retry the provider
because a sink raised. Built-in write failures and exceptions from custom sinks
produce diagnostic warnings, with repeated identical failures reduced to DEBUG;
host logging configuration can hide those diagnostics, so read
`get_logging_health()` (below) when you need to know whether records were lost.
The diagnostics themselves are contained too: an ordinary exception raised by a
host's `logging.Handler` while llmkit reports a problem (a sink failure, a cache
failure, a retry, a backpressure callback error) does not replace the call's
result or the provider's error, and is counted in `get_diagnostics_health()`
(below). Cancellation, `KeyboardInterrupt` and `SystemExit` still propagate. A
handler that blocks is not contained: diagnostics run inline, on the calling
thread or the delivery worker, and wait for it.
A custom sink that returns normally counts as a handoff: llmkit cannot see
whether it actually wrote anything through `write(record) -> None`. Record
capture proves a record was built, not that a sink persisted it.

**Bounded managed delivery.** One daemon worker per process handles sink writes, with room for
256 waiting records plus at most one active write. A full queue drops the incoming
delivery immediately and counts it in logging health; record capture still works.
A normal call waits at most 100 ms, including time queued and writing. A timeout
stops only the wait: accepted delivery can finish later. Cancellation stops waiting
immediately, including when it is already unwinding through a call finalizer.
Cancelled and abandoned streams submit without waiting. These are maintainer-selected defaults,
not benchmark-derived optima.

Configure the policy before the first managed admission:

```python
from llmkit import LogDeliveryPolicy, LocalYamlLogSink, configure_llm_logging

configure_llm_logging(
    LocalYamlLogSink(),
    delivery_policy=LogDeliveryPolicy(queue_capacity=256, delivery_wait=0.1, drain_timeout=1.0),
)
```

`queue_capacity` must be a positive integer (not a bool), `delivery_wait` a finite
number from zero to 0.1 seconds, and `drain_timeout` a finite nonnegative number.
An explicit policy supplied after managed delivery starts raises a configuration
error; omitting it preserves the current policy when swapping sinks. Repeated
wait timeouts, sink swaps and sync-loop restarts never create replacement workers.
A permanently stuck sink can prevent further delivery until process restart.
A sink raising `BaseException` makes the service unavailable; pending delivery is
accounted for as lost. Reentrant calls from the worker submit without waiting,
and worker-originated flushes return immediately as incomplete.

Before queueing, llmkit privately snapshots exact built-in dictionaries, lists
and tuples, recursively, preserving shared references and cycles. Subsequent
mutations to those containers in application inputs or captured records cannot
change the queued copy. Opaque objects and container subclasses retain shared
reference semantics; no custom copy hooks run. This delivery snapshot is separate from the stricter
[call-input snapshot](#input-ownership): it is taken at log submission and also
covers records you construct yourself. It does not promise an atomic view of
concurrent mutation during copying. Snapshot preparation takes time proportional
to the payload and is outside the 100 ms delivery wait; serialization and sink
I/O remain on the worker. Cost depends on container structure: immutable text and
image strings are reused, so serialized byte size alone does not predict copying
time. Queue capacity counts preparation reservations too,
but does not bound payload bytes or caller-owned capture buffers.

Explicit low-level `write_llm_log()`, `capture.record_call()` and `sink.write()`
remain synchronous and unbounded. Managed delivery cannot forcibly terminate
arbitrary sink code or bound unrelated provider, host executor or background work.

**Flushing and exit.** `flush_llm_logs(timeout=None)` and
`await flush_llm_logs_async(timeout=None)` wait for records accepted before flush
entry, using the configured one-second drain budget by default. A finite
nonnegative override selects another budget; zero polls without waiting. The
return value says whether that accepted prefix settled, including failed writes.
Inspect health to distinguish persistence, handoff and failure. Later submissions
do not extend a flush; a timed-out flush retains pending work, and cancellation
of an async flush cancels only its wait.

`run_sync(timeout=...)` and `shutdown(timeout=...)` accept finite nonnegative
numbers up to `threading.TIMEOUT_MAX`, excluding booleans; invalid waits raise
`ValueError` before submission or teardown. Use `None` for an unbounded sync wait; shutdown still applies the managed logging drain budget.
`run_sync` closes an unsubmitted coroutine when rejecting its timeout.
When a `run_sync` wait expires it raises `TimeoutError` with a message naming the
coroutine and the limit, for example `llmkit run_sync: no result from fetch after
600s; the coroutine is being cancelled`; a `TimeoutError` the coroutine raises
itself passes through unchanged.

`llmkit.sync.shutdown()` flushes logging even for async-only applications and
keeps the delivery worker available for later calls. An explicit smaller shutdown
timeout also limits its logging wait. Normal process exit performs one final
bounded drain after applicable sync-loop cleanup, then discards remaining queued
work and counts the loss. An active write remains unconfirmed. The daemon worker
does not keep the process alive. Abrupt termination can lose records; applications
that need delivery evidence should flush and inspect health before exiting.

The exit drain runs from an `atexit` handler, so only a normal interpreter exit
gets it. SIGTERM's default action, SIGKILL, `os._exit()` and a crash end the
process without it, and every queued record is lost without being counted. A
write cut off that way leaves no truncated `*.yaml`, only a hidden `.part` file
that age pruning removes once it is older than the bound. A service stopped with SIGTERM (a container runtime,
systemd, a process manager) can turn the signal into a normal exit, so the drain
runs:

```python
import signal
import sys

# Exit normally on SIGTERM, with 143, the status a shell reports for a SIGTERM kill.
signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))
```

A host that already handles SIGTERM can call `flush_llm_logs()` in its handler
before it exits. Nothing helps against SIGKILL or `os._exit()`.

**Forked processes.** A child created with `os.fork()`, or a `multiprocessing`
worker using the fork start method, gets its own delivery worker, an empty queue
and fresh logging-health counts for the sink it inherited. Records the parent had
already queued stay with the parent, whose worker still writes them. A
`multiprocessing` worker ends with `os._exit()`, so llmkit's exit drain does not
run there: call `flush_llm_logs()` before the worker function returns. Records still queued when such a worker exits without flushing are lost
without being counted.

The synchronous API works in such a child too. The child's first `*_sync` call
starts the child's own sync loop, and the child's normal exit does not wait on
the parent's. The rate limiter starts fresh with the parent's settings: the
parent's in-flight calls, waiting callers, adapted limits and circuit-breaker
state stay with the parent. llmkit's shared locks (sync loop, rate limiter,
cache, transport and logging) are unheld in the child, including the lock of an
`InMemoryLLMCache` installed with `configure_llm_cache`, whose entries stay.
LiteLLM's logging worker starts clean on the child's first call, and the
callbacks the parent had queued run only in the parent. LiteLLM 1.113 and later
fetch the model cost map on a background thread during import; a child forked
before that fetch finishes does not start one of its own and keeps the cost map
the parent had at the fork, which is the one bundled with LiteLLM, so its
`approximate_cost` is priced from that.

The rest is the host's or unsupported. A sync stream opened before the fork
belongs to the parent: its next `next()` in the child raises `RuntimeError`, or
`ValueError` if a parent thread was in the middle of a step at the fork. A test
fake from `llmkit.testing` keeps its own lock as it was at the fork. The locks,
threads and open handles of a custom sink or a custom cache store, and of an
`InMemoryLLMCache` that is not the configured one, are the host's to reset in
the child, for example with `os.register_at_fork`. LiteLLM's own locks are not
reset. A fork made from inside a sink write, or while the parent's interpreter
is exiting, is not supported.

`configure_llm_logging` checks the object you hand it: anything that is neither `None` nor a `LogSink` — including the sink *class* where you meant an instance — raises `TypeError` there and then, rather than being installed and silently swallowing every subsequent call's log. The check is structural, so it tests that `write` exists, not that its signature is right (a type checker catches the rest at the call site). One consequence in your own tests: a bare `MagicMock()` doesn't register as a sink, because structural checks use static attribute lookup and see through no `__getattr__` — stub with `Mock(spec=LogSink)`, a small fake class, or `configure_llm_logging(None)`.

**Installing a sink temporarily: `get_log_sink()`.** `configure_llm_logging` sets; `get_log_sink()` reads back what is installed (`LogSink | None`). Save and restore around a scope rather than guessing what to put back:

```python
from llmkit import configure_llm_logging, get_log_sink

previous = get_log_sink()
configure_llm_logging(MyCapturingSink())
try:
    ...
finally:
    configure_llm_logging(previous)
```

Restoring the returned value is what makes this correct in the two starting states a guess gets wrong: logging deliberately disabled (`None`), and the default sink, which is a *specific instance* carrying its own resolved log directory and housekeeping clock — `configure_llm_logging(LocalYamlLogSink())` puts back an equivalent sink, not the one that was there. Reach for `capture_llm_records()` above when you only want the records; this pair is for genuinely swapping the installed sink.

**Checking for lost records: `get_logging_health()`.** Every attempt builds a record and hands it to the installed sink: that is what "every call is recorded" in [the principles](PRINCIPLES.md#logging-is-on-by-default) means. Getting it onto disk is best-effort, so no record is guaranteed to be stored. A record can be lost to a full delivery queue, to delivery that is closed or unavailable, to the exit drain running out of time, to a write that fails or a sink that raises, or to a process that ends without its exit drain (see **Flushing and exit** above). The first record an installation drops (a full queue, closed or unavailable delivery, an exit drain that timed out) logs one WARNING on `llmkit.logging` naming `get_logging_health()`; later drops are only counted, and `configure_llm_logging` re-arms the warning. A failed write has its own warning, described above. A process that ends without its exit drain loses its queued records without counting them. What llmkit can detect, it counts, independently of whether any warning was displayed. `get_logging_health()` returns a frozen `LoggingHealth` snapshot:

```python
from llmkit import flush_llm_logs, get_logging_health

settled = flush_llm_logs()
health = get_logging_health()
if health.failed or health.dropped:
    print(f"write failures={health.failed}, dropped={health.dropped}")
if not settled and (health.queued or health.in_flight):
    print(f"still pending: queued={health.queued}, in_flight={health.in_flight}")
```

A flush that returns `False` has not lost anything yet: records still `queued` or `in_flight` can be written later, or lost if the process exits first.

**The log folder says when records are missing.** Under the built-in sink, records lost before reaching any write are also counted by reason and written into `index.jsonl` with the installation's next successful write, one marker line per reason, beside the record that write produced:

```json
{"dropped": 17, "reason": "log delivery queue full", "timestamp": "2026-12-14T09:30:00.123456+00:00", "process_id": "4242-1a2b3c4d", "format_version": 1, "llmkit_version": "0.14.0"}
```

A marker has no `file` key and carries no prompt, response, request, error text or other record content. `timestamp` is when the marker was written, so retention ages it like a call. The reasons are `log delivery queue full`, `log delivery closed or unavailable`, `log delivery worker stopped`, `exit drain timed out` and `record preparation failed`. Each loss is counted in exactly one marker. List them with the `index_lines` function defined under [The record format is a versioned contract](#the-record-format-is-a-versioned-contract):

```bash
index_lines | jq -c 'select(.dropped)'
```

Markers are a lower bound: no marker means no loss was marked, not that none happened. A loss is not marked unless a later write in the same installation succeeds, which may never come after delivery closed or became unavailable, a stopped worker, an exit drain that timed out, or a worker thread that failed to start (each ends managed delivery, so only a later direct `write_llm_log()` or `capture.record_call()` can carry them); after a queue filled by another installation's records; or when the installation's last write failed or was skipped by `transform`. Never marked: losses under a custom sink, which owns no folder, and a process that ends without its exit drain. Write failures and raising sinks are not marked either; they have their own warning and count in `failed`. Compare by reason: the marker lines' `dropped` values sum to `get_logging_health().dropped`, plus `preparation_failed` under `record preparation failed`, for the losses a later write followed. A failed marker write warns once through the index's warning, changes no health counter, and leaves its counts for the next write.

- `sink` is `"disabled"` (logging set to `None`), `"builtin"` (`LocalYamlLogSink`), or `"custom"`.
- `written` counts records the built-in sink wrote to disk. `degraded` counts those whose index line or retention housekeeping failed afterwards (the YAML file exists, but `index.jsonl` may lack its line), and the first record a default sink wrote in the per-user directory after a [fallback](#where-the-logs-go): its project folder could not hold files, or the current directory was gone.
- `handed_off` counts records a custom sink accepted by returning normally. llmkit cannot see past that return, so a handoff is not evidence the record was stored.
- `failed` counts records lost to a detected failure: preparation failed, the built-in write failed, its `transform` failed, a sink raised, or a sink broke its return contract.
- `skipped` counts records the built-in sink's [`transform`](#redacting-records-transform) chose not to write by returning `None`. A skip is not a failure, a drop or a write.
- `queued` includes waiting records and snapshot preparation reservations; `in_flight` counts active managed writes for the installation.
- `dropped` counts rejected or discarded delivery, including a full queue; `unavailable` identifies admission failures when the service cannot accept work. `preparation_failed` counts snapshot or worker-startup failures, also included in `failed`.
- `wait_timeouts` counts expired caller waits. A timeout is not proof of loss: a later successful write still counts in `written` or `handed_off`.
- `last_failure` is a `LoggingFailure` naming the stage (`write`, `index`, `housekeeping`, `sink_raised`, `contract`, `transform`, or `location`, the fallback to the per-user directory, whose error is the one the project folder raised, or the one reading a deleted current directory raised), the `"Type: message"` error text (the type name alone for `transform`, whose message may quote the record), the record's feature and label, and the time. It never holds the prompt or response. Admission, preparation and worker-termination counters retain no exception text and do not replace this last sink failure. `last_success_at` is the time of the last write or handoff.

Counts belong to the installation bound at submission and reset on every `configure_llm_logging` call, so a temporary swap clears visible counts even when it restores the same sink. A forked child starts from zero; the parent's counts stay with the parent (see **Forked processes** above). Older queued records still use their original sink and counters. Counts are lock-guarded; a write in progress has no completion outcome yet. A user `atexit` handler registered after `import llmkit` runs before llmkit’s final drain: explicitly flush and inspect health there if needed, checking the flush result rather than assuming delivery completed.

**Checking for lost diagnostics: `get_diagnostics_health()`.** Logging health answers whether records were lost; diagnostics health answers whether llmkit's own warnings were lost, so a sink failure whose warning is also lost increments both, for different reasons. When a host `logging.Handler` raises while handling a record on an `llmkit.*` logger, llmkit discards that record, keeps the call's outcome, and counts the loss in a frozen `DiagnosticsHealth` snapshot:

```python
from llmkit import get_diagnostics_health

diagnostics = get_diagnostics_health()
if diagnostics.lost:
    print(f"lost diagnostics={diagnostics.lost}, last={diagnostics.last_loss}")
```

- `lost` counts diagnostics whose logging call raised, since the process started. It is process-wide and never reset, because it is not tied to a sink installation. A forked child starts with its parent's count.
- `last_loss` is a `DiagnosticLoss` naming the logger, the level of the lost record, the handler's `"Type: message"` error text and the time, or `None` when nothing was lost.

A lost diagnostic is not reported through logging again, since the broken handler would only raise again. A handler that blocks rather than raises is not detected here.

The shipped `LocalYamlLogSink` additionally exposes the path it wrote via its own `write_returning_path(record) -> Path | None` method — that file detail stays off the shared `LogSink` contract, and it is what powers `capture_llm_log_paths()` internally. A sink that defines `write_returning_path` opts into path capture and must honor that return type: anything else is treated as a failed write (one warning, no captured path), so `capture_llm_log_paths()` only ever hands you real `Path`s.

An OpenTelemetry exporter (e.g. to Langfuse/Phoenix) is a natural future `llmkit[otel]` extra; the pluggable seam makes it a non-breaking addition.

## Response cache

When an application sends the same request twice, the second one is normally paid for and waited on all over again. Configure a response cache and llmkit answers the repeat from the stored answer instead — no provider call, no rate-limiter slot, no retry budget — and still writes the call's log record, marked as a hit:

```python
from llmkit import InMemoryLLMCache, configure_llm_cache

configure_llm_cache(InMemoryLLMCache(max_entries=1024))   # None (the default) turns it off
configure_llm_cache(my_store, timeout=0.25)                # seconds per store read or write; 1.0 by default
```

`InMemoryLLMCache(max_entries=...)` requires a positive non-bool integer;
invalid values raise `ValueError` before cache state is initialized.

The cache is read by `structured_llm_call`, `text_llm_call` and their sync wrappers, and by `text_llm_call_stream` and its sync form; the tool families and decision calls do not read it. A streamed and a buffered text request for the same prompt are the same request, so either one answers the other. With no cache configured — the default — nothing changes: every request is byte-identical to one sent before this feature existed.

What a configured cache does on each call that reads it:

- **Hit.** When an earlier successful call stored an answer for the same request, the call returns it. The store holds the answer text the provider sent, and a structured hit validates that text once, with the same strict rule as the paid call, into a fresh instance of your schema, so it equals the paid answer. A stored entry that does not decode is a miss, with one warning on the `llmkit.cache` logger. Your `on_result` hook still runs on it; if the hook rejects the stored answer, that rejection is recorded as its own attempt (see below), this call then goes to the provider, and the new answer replaces the old one. A streamed call replays the stored text as **a single chunk** and then ends — it does not re-create the chunking of the stream that stored it — so code that parses a stream incrementally receives the whole answer at once; to exercise incremental parsing, split the text in your own test double.
- **Identical requests in flight at once.** Buffered requests that start before an identical one has finished share its provider call: the first runs, the rest wait for its answer and record hits. If the first fails or is cancelled, each waiting call goes to the provider on its own retry budget. This works within one process; requests from separate processes each reach the store on their own. Streams take no part: a stream's answer is complete only when your code has read its last chunk, so an identical stream in flight is neither waited on nor waits, each pays for its own answer, and a stream never holds up a buffered call.
- **Miss.** The call runs exactly as it would without a cache. Only an answer that comes back cleanly is stored — never an attempt that raised, an answer your `on_result` rejected, a truncated, filtered or provider-failed answer in any lane, or a stream your code stopped reading before its end. Truncation is classified from `finish_reason="length"`; content filters and demonstrated native failures are rejected separately, without inspecting message text.

A cache returns the *first* sample for a request. That is the point, but it changes behaviour for a caller that re-sends a prompt to get a different draft. Opt such a call out with `cache=False`, on the call or on `LLMCallOptions`; it then neither reads, waits on, nor writes the cache. A stream has no `on_result` hook, so outside an enclosing `with_retries` loop `cache=False` is how a stream asks for a fresh sample:

```python
draft = await text_llm_call(prompt, feature="drafting", temperature=1.0, cache=False)
```

The re-roll pattern in [Wrapping your own work](#wrapping-your-own-work-with_retries) needs no opt-out: a pass that an enclosing `with_retries` loop re-runs, because your code rejected the previous answer, skips the lookup, asks the provider for a new sample, and stores it in place of the rejected one.

### What counts as the same request

llmkit computes the key, because only llmkit holds the resolved request. `llm_cache_key` is a sha256 over, in a fixed order: a key-format version (`llmkit.cache.LLM_CACHE_KEY_VERSION`, now 5, so entries an earlier release stored miss once and are replaced); the provider's name; the model as routed to LiteLLM (your `model`, or the provider default); the provider's endpoint settings — `api_base`, `extra_body`, `aws_region_name`, `vertex_project` and `vertex_location`, where present; the messages as sent; the output schema's JSON schema, or `"text"`; `temperature` (the value you asked for, even when the model refused it and llmkit omitted it on the wire); `max_tokens`; the effective reasoning effort (yours, or the provider's configured one); and, for a structured call, the provider's structured-output mode and strict-schema setting.

The [service tier](#service-tier) is not part of the key either: requests that differ only in tier share one stored answer, and a buffered request waits for an identical one already in flight whatever tier either asked for. The tier is still checked first: a tier the call's route cannot honour raises `ServiceTierUnsupportedError` even when the cache holds an answer for the same request, and so does a `service_tier` in the provider's own `completion_kwargs()`.

`timeout` is not part of the key because it does not change the answer. An identical buffered request joining one already in flight waits for the rest of the leader's provider pass — its attempts, backoff sleeps and any rate-limiter queue wait — not one round trip, and the follower's own `timeout` does not bound that wait. The leader releases its followers as soon as that pass answers, fails or is cancelled, before it writes the answer to the cache, so what bounds the pass (the leader's per-request `timeout` on each round trip and its retry budget) bounds the follower too; a rate-limiter queue wait is bounded by neither, for the leader or the follower. If the leader failed or was cancelled, the follower then runs on its own budget. A follower deadline sized like one round trip would expire while a healthy leader was retrying or queued for a rate-limiter slot and send a duplicate request, which is what joining exists to prevent, so there is none.

Cache reads and writes have their own budget, the `timeout` passed to `configure_llm_cache`: 1.0 second unless configured, `None` to turn it off. A read that overruns it is cancelled and becomes a miss, so the call goes to the provider; a write that overruns it is cancelled and dropped, and the call returns its answer unchanged. Either is reported like any other store failure, below. Omitting `timeout` on a later `configure_llm_cache` call keeps the configured value, including when you only swap the store or turn caching off. The budget works by cancelling the store's await, so it bounds an asynchronous store that honours cancellation. A store that blocks the event loop synchronously, or that catches the cancellation and carries on, is outside it; bound your own I/O as well, with your client's timeout. A caller can bound an entire async call with its own cancellation scope, but cancellation does not terminate synchronous blocked code.

For schema-backed models the key also includes the original schema snapshot, selected dialect, and format-assertion policy, so contracts with identical provider guidance still have separate cache entries. Caller-written Pydantic models keep their existing key format.

Credentials are never part of the key, so rotating an API key keeps your hits. `feature` and `label` are telemetry, not part of the request, so two features asking the identical question share one answer. Two schemas with the same fields in a different order are different requests, because the order is sent to the model and steers the order it writes fields in. A valid request that cannot be fingerprinted — for example, a third-party provider missing an attribute the key reads or supplying an unserialisable endpoint setting — skips the cache and runs normally. Unsupported nested prompt data is rejected by the [input ownership check](#input-ownership) before the cache is consulted. Version 5 retires older entries that could associate a pre-mutation key with an answer to changed inputs.

### What a hit looks like in the log

A hit writes one record like any call, with `cache_hit: true` and `requests: []`. It has its own `call_id`, and `source_call_id` names the paid call whose answer it returned. `approximate_cost` is `0.0`, `usage` and `queue_wait_ms` are `null` (no tokens spent, no rate-limiter slot taken), `requested_service_tier` is the call's resolved `service_tier` setting, as on a paid call, and `served_service_tier` is `null` (no provider served it; the cache key does not include the tier), and `duration_ms` is the lookup plus any wait on an identical request in flight — for a streamed hit, also the time your code spends on its one chunk. A streamed hit's `schema` is `stream`. Closing the replay early records `STREAM_ABANDONED_ERROR`. Cancellation delivered into the replay records `CancelledError`. Both still carry `cache=hit` and `$0`, and read `retry: final:cancelled`. A stored answer your `on_result` hook rejects is recorded the same way: `# ERROR`, `cache=hit` and `$0`, with `response` the rejected answer and `error` the exception your hook raised (its own type, such as `ResultValidationError` or an exception in your `validation_retry_on`; a hook exception outside that set is recorded and then raised to you), and the provider attempt that follows has the same `call_id` and the next `attempt`. A request that waits on an identical one in flight and rejects both the stored answer and the in-flight one writes one such record for each. The YAML header's second line carries `cache=hit`, followed on a failed hit by its `retry` value, such as `retry=retrying` for a rejected answer (the first line keeps its shape), and the `index.jsonl` line carries `"cache_hit": true`, so one scan of the index lists every hit:

```text
# ok | reports/exec_summary | google/gemini-3.1-flash-lite | Summary | 2ms | $0
# 2026-06-05T14:25:02.118204 | call=4be0d913 attempt=1 cache=hit
```

### Write your own store

`InMemoryLLMCache` is a bounded, in-process LRU (256 entries by default): right for a script or a test run, and gone when the process exits. For persistence, sharing between workers, tenant scoping or time-based expiry, supply your own store — any object with two async methods:

```python
import dataclasses
import json

from llmkit import LLMCacheEntry, configure_llm_cache

class RedisLLMCache:
    def __init__(self, client, ttl_seconds: int) -> None:
        self._client = client          # e.g. a redis.asyncio.Redis
        self._ttl = ttl_seconds

    async def get(self, key: str) -> LLMCacheEntry | None:
        raw = await self._client.get(f"llm:{key}")
        return None if raw is None else LLMCacheEntry(**json.loads(raw))

    async def set(self, key: str, entry: LLMCacheEntry) -> None:
        payload = json.dumps(dataclasses.asdict(entry))
        await self._client.set(f"llm:{key}", payload, ex=self._ttl)

configure_llm_cache(RedisLLMCache(redis_client, ttl_seconds=86_400))
```

`LLMCacheEntry` is a frozen dataclass of plain strings — `response` (the answer text the provider sent, for a structured call too), `schema`, `provider`, `model`, and the `call_id` of the call that stored it — so any store can persist it. It has no expiry field: retention is the store's policy, as it is a log sink's.

A store owes llmkit two things beyond the two methods: it bounds its own I/O, and its `get` and `set` honour cancellation. llmkit cancels a read or write that overruns the cache `timeout` (above) and moves on, so a store whose client has no timeout is still cut off, provided the cancellation reaches the await it is stuck in.

`configure_llm_cache` checks what you hand it, as `configure_llm_logging` does: a non-cache, or the class where you meant an instance, raises `TypeError` there and then, and a bare `MagicMock()` does not match. `get_llm_cache()` reads back what is installed, for save-and-restore. An ordinary exception from a cache read or write, or one that overruns the cache `timeout`, does not fail the provider call: a failed read becomes a miss, a failed write is dropped and the call returns its answer, and llmkit logs one warning on the `llmkit.cache` logger saying which, with repeats of the same failure at DEBUG until the cache is reconfigured. An overrun logs as a `TimeoutError` naming the operation and the budget; a `TimeoutError` your store raised itself is logged as yours.

## Configuration

`LLMClientConfig` is flat and carries only what a call needs:

```python
@dataclass(frozen=True)
class LLMClientConfig:
    provider: Provider               # a member: OPENROUTER | OLLAMA | GOOGLE | ANTHROPIC | OPENAI | DEEPSEEK | BEDROCK | VERTEX | CEREBRAS | MOONSHOT | ALIBABA
    model: str | None = None         # None -> the provider's own default model
    api_key: str | None = None       # bearer providers only; masked in repr; else the provider env var, else raises
    base_url: str | None = None      # endpoint: config, else the provider's env var if it reads one, else its default if it has one (sent as api_base; see below); not accepted by Bedrock or Google's Agent Platform
    reasoning_effort: ReasoningEffort | None = None  # "disable" | "lowest" | "low" | "medium" | "high", or any provider value
    aws_region_name: str | None = None   # AWS Bedrock region; not accepted by any other provider
    vertex_project: str | None = None    # Google's Agent Platform GCP project; not accepted by any other provider
    vertex_location: str | None = None   # Google's Agent Platform region (data residency); not accepted by any other provider
    gemini_structured_output: Literal["schema", "json"] = "schema"  # Gemini strategy; a non-default value is not accepted by any other provider
    service_tier: ServiceTier | None = None  # "default" | "flex" | "priority", or a provider's own tier name; see Service tier
```

When `model` is omitted or empty, these are the built-in defaults (before
LiteLLM route prefixes). Pin `model` explicitly when you need stable selection.
The last column is OpenRouter's id for the same model, from OpenRouter's model
list; *(none)* marks OpenRouter's own row and Ollama's local model:

| Provider | Default model | On OpenRouter |
|---|---|---|
| `OPENROUTER` | `google/gemini-3.1-flash-lite` | *(none)* |
| `GOOGLE` | `gemini-3.1-flash-lite` | `google/gemini-3.1-flash-lite` |
| `VERTEX` | `gemini-3.1-flash-lite` | `google/gemini-3.1-flash-lite` |
| `ANTHROPIC` | `claude-sonnet-4-6` | `anthropic/claude-sonnet-4.6` |
| `OPENAI` | `gpt-4.1-mini` | `openai/gpt-4.1-mini` |
| `DEEPSEEK` | `deepseek-chat` | `deepseek/deepseek-chat` |
| `CEREBRAS` | `gpt-oss-120b` | `openai/gpt-oss-120b` |
| `MOONSHOT` | `kimi-k3.1-pro` | `moonshotai/kimi-k3.1-pro` |
| `ALIBABA` | `qwen3.7-plus` | `qwen/qwen3.7-plus` |
| `BEDROCK` | `us.anthropic.claude-haiku-4-5-20251001-v1:0` | `anthropic/claude-haiku-4.5` |
| `OLLAMA` | `llama3.2` | *(none)* |

The defaults are declared by `_default_model` in each module under
[`src/llmkit/providers/`](src/llmkit/providers/), and a test checks this table
against them. Bedrock also needs a region, and Google's Agent Platform a project
and location; each comes from the config or, when unset, from the environment.
See [their setup and endpoint caveats](#bedrock-and-vertex-do-not-own-their-endpoints).
To run the same model on another route, see
[Switching provider for a whole program](#switching-provider-for-a-whole-program).

**`provider` takes a member, and a name read from settings is parsed first.**
`Provider(value)` ignores case, so `Provider("Ollama")` is `Provider.OLLAMA`,
and an unknown name raises `ValueError` listing every member. A string passed
to `LLMClientConfig` (or `make_provider`) unparsed raises `TypeError` at
construction, naming `Provider(value)`:

```python
config = LLMClientConfig(provider=Provider(settings["llm_provider"]))
```

**Populating a knob the selected provider does not read is rejected, not
ignored.** Each provider declares which provider-shaped fields it honours, and
`build_provider` / `make_provider` raise a clear `ValueError` if the config
carries any other populated one — an `api_key` for Bedrock or Google's Agent Platform, a `base_url`
for a fixed-endpoint provider, a non-default `gemini_structured_output` for a
non-Gemini provider. Populate only the fields the active provider uses. A config
generically filled from a settings object therefore cannot *look* like it pinned
a credential or endpoint that was in fact dropped.

**`api_key` is masked in the config's `repr`.** A set key renders as
`api_key=<redacted>`, so a stray `print(config)`, log line, or traceback never
leaks the credential; its presence still shows for debugging.

**Bearer-key resolution is explicit.** The key-authenticated providers below
resolve their key from `api_key` if set, else the provider's own environment
variable, else they raise at construction naming the variable — no silent
fallback to an ambient key:

| Provider | Environment variable |
|----------|----------------------|
| `OPENROUTER` | `OPENROUTER_API_KEY` |
| `ANTHROPIC` | `ANTHROPIC_API_KEY` |
| `OPENAI` | `OPENAI_API_KEY` |
| `DEEPSEEK` | `DEEPSEEK_API_KEY` |
| `GOOGLE` (AI Studio) | `GEMINI_API_KEY` |
| `CEREBRAS` | `CEREBRAS_API_KEY` |
| `MOONSHOT` | `MOONSHOT_API_KEY` |
| `ALIBABA` (QwenCloud) | `QWENCLOUD_API_KEY` |

`OLLAMA` needs no key; `BEDROCK` and `VERTEX` authenticate through their ambient
AWS / Google credential chains ([see below](#bedrock-and-vertex-do-not-own-their-endpoints)), so none of the three accepts an
`api_key`.

**Endpoint resolution is explicit too.** Every provider that accepts a
`base_url` resolves its endpoint the same way — the configured `base_url` if
set, else the first non-empty environment variable in the order below, else
llmkit's own default — and sends the result on the wire as `api_base`. (`GOOGLE`
is the one exception, deliberately: it owns no default, so with nothing
configured it sends no `api_base` at all — see below.) So the endpoint is
llmkit's decision, readable up front from the provider's
`completion_kwargs()`, rather than something LiteLLM's internal chain resolves
later. The resolution runs **per call**, not when the provider is constructed,
so it reflects the environment the call actually goes out in: `import llmkit`
does not import LiteLLM (that is deferred to the first call) and importing
LiteLLM is what runs `load_dotenv()`, so a provider built once at startup with
`make_provider(...)` and used later would otherwise answer from an environment
the host's `.env` had not been read into yet.

| Provider | Environment variable(s), in precedence order | Default endpoint |
|----------|----------------------------------------------|------------------|
| `OPENROUTER` | *(none)* | `https://openrouter.ai/api/v1` |
| `ANTHROPIC` | `ANTHROPIC_API_BASE`, then `ANTHROPIC_BASE_URL` | `https://api.anthropic.com` |
| `OPENAI` | `OPENAI_BASE_URL`, then `OPENAI_API_BASE` | `https://api.openai.com/v1` |
| `DEEPSEEK` | `DEEPSEEK_API_BASE` | `https://api.deepseek.com/beta` |
| `CEREBRAS` | `CEREBRAS_API_BASE` | `https://api.cerebras.ai/v1` |
| `MOONSHOT` | `MOONSHOT_API_BASE` | `https://api.moonshot.ai/v1` |
| `ALIBABA` (QwenCloud) | `QWENCLOUD_API_BASE` | `https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1` (Singapore) |
| `GOOGLE` (AI Studio) | `GEMINI_API_BASE` | *(none — LiteLLM picks, see below)* |
| `OLLAMA` | *(none)* | `http://localhost:11434` |
| `BEDROCK` | `AWS_BEDROCK_RUNTIME_ENDPOINT` — read by **LiteLLM**, not llmkit | derived from `aws_region_name` by LiteLLM |
| `VERTEX` | `VERTEXAI_API_BASE`, outranked by the `litellm.api_base` global — both read by **LiteLLM**, not llmkit | derived from `vertex_location` by LiteLLM |

The last two rows (`BEDROCK`, `VERTEX`) are governed differently from the rows above them, and the
[section below](#bedrock-and-vertex-do-not-own-their-endpoints) says why and what
it costs.

**`GOOGLE` is the one provider with no llmkit default**, and the absence is
deliberate: its base is the one that cannot be a constant. The AI Studio base
carries an API *version* that LiteLLM derives **from the model** — `v1alpha` for
Gemini 3 and newer, `v1beta` otherwise — and it applies that only when no
`api_base` is given; a base that *is* given is used verbatim (that derivation
is unchanged at litellm 1.104.0, the then-supported floor). Measured against
litellm 1.92.0 (2026-07-21): pinning
`https://generativelanguage.googleapis.com/v1beta` sent `gemini-3-pro-preview`
to `/v1beta` where it had gone to `/v1alpha`, and pinning the bare host dropped
the version segment entirely — so any static default would silently change the
wire shape for some models, which is the one thing this resolution promises not
to do. Deriving the version inside llmkit would be endpoint *computation*, the
gateway-shaped work the library deliberately does not do. So for Google: a
configured `base_url` wins, else `GEMINI_API_BASE`, else **no `api_base` is sent
at all** and LiteLLM picks the endpoint, and with it the model's API version.
That last case has a real, scoped cost: with neither configured, Google's
endpoint can still come from a source llmkit does not read — notably the
`litellm.api_base` module global. Naming a `base_url` or setting
`GEMINI_API_BASE` closes it.

**llmkit reads the listed variables itself**, in the order shown (LiteLLM's own
measured precedence), so a host can point its endpoint with one of them. The
resolution is *closed* for `OPENAI`, `ANTHROPIC`, `DEEPSEEK`, `CEREBRAS`, `MOONSHOT`, `ALIBABA`, and a `GOOGLE`
that has a `base_url` or `GEMINI_API_BASE`: for those, sources llmkit does not
read cannot choose the endpoint — the `litellm.api_base` module global, a
LiteLLM key-management backend serving one of these names, or an alias some
future LiteLLM release adds. That is a closed list rather than a blocklist
chasing an unversioned dependency, and it is the same bargain `api_key`
strikes: make the ambient fallback explicit, documented, and tested rather than
delete it.

Two cases sit **outside** that closure. `GOOGLE` with neither `base_url` nor
`GEMINI_API_BASE` set is one, per the paragraph above. `OLLAMA` is the other,
and structurally so: both of its LiteLLM dispatch arms order the chain
`litellm.api_base or api_base or …` — inverted relative to every other route —
so for Ollama alone the module global outranks even the `api_base`
llmkit sends (measured against litellm 1.92.0, 2026-07-21; the same ordering is
in litellm 1.104.0, the then-supported floor). That is accepted
rather than fixed: it is a global a host has to set deliberately inside its own
process, not something the ambient environment or a stray `.env` can reach, and
closing it would mean reaching into a dependency's globals.

`OPENROUTER` and `OLLAMA` deliberately read **no** endpoint variable: both
already named their endpoint in every configuration (a default that is a real
URL, overridable via `base_url`), so honouring extra variables would widen the
ambient surface for no gain.

### `MOONSHOT` and `ALIBABA`

Both call the vendor's OpenAI-compatible API directly, through LiteLLM's native
`moonshot/` and `qwencloud/` routes, on a first-party key. Alibaba pins structured
output to `instructor.Mode.JSON_SCHEMA` without the strict upgrade. Moonshot pins
`instructor.Mode.JSON` (a JSON-object response format with the schema in the
prompt, validated locally), because Moonshot does not reliably enforce a JSON
schema: with thinking on, `kimi-k2.6` answered requests carrying one with fenced
JSON under other keys, while `Mode.JSON` validated on the first attempt on
`kimi-k2.6`, `kimi-k3` and `kimi-k3.1-pro`. Both default models reason unless
told not to. Measured live on 2026-11-14 against
litellm 1.104.0 (the then-floor), 1.106.6 and 1.109.1, on the default models:

- **Moonshot (Kimi)** reads `MOONSHOT_API_KEY` (keys from
  [platform.kimi.ai](https://platform.kimi.ai)) and `MOONSHOT_API_BASE`, else
  `https://api.moonshot.ai/v1`; a `base_url` such as Moonshot's China endpoint
  reports its host in the route name (`Moonshot (api.moonshot.cn)`). **A named
  `tool_choice` needs thinking off**: with thinking on, the default and at
  `"low"` too, Moonshot answers a 400 (`tool_choice 'specified' is incompatible
  with thinking enabled`). llmkit does not turn thinking off for you, which would
  change what the call does; pass `reasoning_effort="disable"` on a call that
  names its tool. `"required"` is not enforced: LiteLLM removes it and appends a
  user message asking the model to pick a tool. An unforced turn, `"none"` and
  nested tool schemas work, and a streamed tool turn interleaves prose and the
  call.
- **Alibaba (Qwen, via QwenCloud)** reads `QWENCLOUD_API_KEY` (keys from
  [qwencloud.com](https://www.qwencloud.com)) and `QWENCLOUD_API_BASE`, else
  QwenCloud's Singapore pay-as-you-go endpoint,
  `https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1`. **Keys are
  regional**: an account in another region sets `base_url` or
  `QWENCLOUD_API_BASE` to its own region's endpoint. llmkit always sends an
  endpoint and a key, so LiteLLM's own `qwencloud/` default
  (`dashscope-intl.aliyuncs.com`) and its `DASHSCOPE_API_KEY` fallback are never
  reached. An unforced turn, a named `tool_choice`, `"required"`, `"none"` and
  nested tool schemas all work with thinking on. **With thinking on, a streamed
  tool turn sent no prose before its call** (observed twice), so a chat panel
  gets nothing to render until the call arrives; with thinking off, prose and
  the call interleaved.

Tools plus a response schema in one request were measured on neither, so
`compose_tools_schema` is off and `output_schema=` on a tool call raises
`ComposeUnsupportedError`; use the [two-step pattern](#tool-calls-with-a-structured-final-answer).
Both report usage on the text and tool streams, and their cost estimates come
from LiteLLM's cost map, which prices `qwen3.7-plus` by token tier. Their
`reasoning_effort` translation is listed per route with the others, below.

### `BEDROCK` and `VERTEX` do not own their endpoints

These two reject `base_url` outright, and llmkit sends them no `api_base`:
their endpoints are *derived* rather than configured — Bedrock's from
`aws_region_name`, the endpoint for Google's Agent Platform from `vertex_location`. llmkit names an endpoint
where the endpoint is a constant it can measure once; where it is computed from
an input llmkit does not own, llmkit declines to compute it and LiteLLM's own
resolution stays in charge. (Google AI Studio with neither `base_url` nor
`GEMINI_API_BASE` set is the third case in that same family, for the API-version
reason above.) The alternative would be llmkit constructing regional URLs — the
gateway-shaped work this library [deliberately does not do](PRINCIPLES.md), and
for Google's Agent Platform it would mean running Google credential resolution just to build a
path, since the project id comes from ADC.

**The cost is scoped, and it is sharper here than elsewhere, because these are
the two providers whose region knob is a residency control.** An ambient
endpoint value overrides the region you pinned. With the current default and
the `us` multi-region location explicitly pinned in both arms:

```text
BEDROCK, aws_region_name="eu-central-1"
  nothing set   -> https://bedrock-runtime.eu-central-1.amazonaws.com/model/us.anthropic.claude-haiku-4-5-20251001-v1%3A0/converse
  with the var  -> https://hijacked.invalid/model/us.anthropic.claude-haiku-4-5-20251001-v1%3A0/converse

VERTEX, vertex_location="us"
  nothing set   -> https://aiplatform.us.rep.googleapis.com/v1/projects/<p>/locations/us/publishers/google/models/gemini-3.1-flash-lite:generateContent
  with the var  -> https://hijacked.invalid/v1:generateContent
```

Four things that matter if you pin residency:

- **What travels.** Google's Agent Platform sends the ADC-minted `Authorization: Bearer ya29.…`
  to the overridden host; Bedrock hands it a live SigV4 signature over the real
  payload. This is credential exposure as much as region drift. Bedrock's SigV4
  scope keeps following the region you pinned, so redirecting to a *different
  AWS region* fails loudly on signature; redirecting anywhere else succeeds
  silently.
- **Google's Agent Platform has two endpoint sources, Bedrock has one.** For Google's Agent Platform, LiteLLM
  resolves `api_base or litellm.api_base or VERTEXAI_API_BASE` on one line, and
  the in-process global **outranks** the variable — no environment hygiene
  reaches a global that any dependency or notebook cell can set. Bedrock's route
  never consults that global. (`VERTEX_API_BASE`, without the `AI`, is
  embeddings-only and does not affect completions.)
- **Google's Agent Platform replaces the whole URL rather than swapping the host**, composing
  `"{value}:{action}"` — so a value carrying a path or trailing slash redirects
  silently, while a *bare host* fails loudly with `Invalid port:
  'generateContent'` and sends nothing. Do not read a crash as the only failure
  mode.
- **`printenv` is not a valid check.** Importing LiteLLM runs `load_dotenv()`,
  and its search walks up from the installed package directory — so a `.env`
  sitting above your virtualenv is in force from any working directory. Both
  names are read through LiteLLM's `get_secret`, which also consults a
  configured key-management backend. An empty string is safe; a stray value is
  not.

**Google's Agent Platform has a second residency override with no environment variable
involved.** LiteLLM reroutes a pinned `vertex_location` to a model's first
`supported_regions` entry when its shipped cost map lists regions that exclude
yours, warning only on the verbose logger. llmkit's `gemini-3.1-flash-lite`
default requires the `global`, `us`, or `eu` multi-region endpoint; the
maintained configuration uses `us`. The installed cost map is dependency data,
not a guarantee — so check a region-sensitive workload against the endpoint it
actually reaches.

`aws_region_name` is the only AWS-shaped field, and it carries **only** the region. AWS Bedrock authenticates through the standard **AWS credential chain** (environment, shared config, or instance/role), so Bedrock secrets never pass through `LLMClientConfig`; leave the region `None` too and it resolves from the chain (`AWS_REGION_NAME` / `AWS_REGION`). Bedrock routing needs `boto3` for request signing — install it with the opt-in extra:

```bash
pip install "omg-llmkit[bedrock]"
```

The default model is Claude Haiku 4.5 via its **cross-region inference profile** id (`us.anthropic.claude-haiku-4-5-20251001-v1:0`) — current Claude models on Bedrock are typically reached through inference profiles rather than plain on-demand ids. Pass a different profile- or partition-prefixed id as `model` (e.g. `eu.anthropic.claude-...`) when your account routes elsewhere.

`vertex_project` and `vertex_location` are the equivalents for Google's Agent Platform and are not accepted by any other provider. Google's Agent Platform reaches the same Gemini models as the `GOOGLE` (AI Studio) provider, but through Google Cloud — and like Bedrock it carries **no secret** here: Google credentials resolve from **Application Default Credentials** (`gcloud auth application-default login`, `GOOGLE_APPLICATION_CREDENTIALS`, or a workload-identity / metadata-server token), never through `LLMClientConfig`. Leave `vertex_project` / `vertex_location` `None` to resolve them from the environment (`VERTEXAI_PROJECT` / `VERTEXAI_LOCATION`), with the location otherwise falling back to LiteLLM's default, `us-central1`, which does not serve the default model. Google's Agent Platform routing needs `google-auth` to mint its OAuth token — install it with the opt-in extra:

```bash
pip install "omg-llmkit[vertex]"
```

**`vertex_location` is the data-processing residency control.** It selects the endpoint where the request is processed, so a regional value (e.g. `vertex_location="europe-west4"`) pins in-region processing; the `"global"` endpoint gives no residency guarantee. LiteLLM builds three endpoint shapes from it, not one: `"global"` yields `https://aiplatform.googleapis.com`, a multi-region geography (`"us"`, `"eu"`) yields `https://aiplatform.<geo>.rep.googleapis.com`, and any other value yields `https://<location>-aiplatform.googleapis.com`. llmkit does not construct that URL and does not send an `api_base` — see [`BEDROCK` and `VERTEX` do not own their endpoints](#bedrock-and-vertex-do-not-own-their-endpoints), which also covers the two ways a pinned location can be overridden. The default model is Gemini 3.1 Flash-Lite (parity with the AI Studio provider) and requires `global`, `us`, or `eu`; the maintained configuration uses `us`. As with AI Studio, reasoning can consume output tokens; choose the model's supported `reasoning_effort` and a sufficient `max_tokens` budget. Gemini 3 and later cannot turn thinking off, so `"disable"` raises there; send `"lowest"`, as described below.

> **A residency region can constrain which model you may use.** Gemini model availability is region-specific, so a region you pick for residency may not host the `gemini-3.1-flash-lite` default; it requires the `global`, `us`, or `eu` multi-region endpoint. A model that isn't deployed in your region fails with an Agent Platform `400 FAILED_PRECONDITION` ("Precondition check failed."), which is an *availability* error, not an auth one. Pin a model your region actually serves. Check the [Gemini on Google's Agent Platform locations table](https://cloud.google.com/vertex-ai/generative-ai/docs/learn/locations) for your region.

**`gemini_structured_output` picks Gemini's structured-output strategy** and is read only by the two Gemini providers (`VERTEX`, `GOOGLE`); a non-default value on any other provider is rejected (the default `"schema"` is always accepted). `"schema"` (the default) keeps Gemini's native JSON-schema constrained decoding (`instructor.Mode.JSON_SCHEMA`) with server-side schema enforcement — the pre-existing wire behavior, unchanged. `"json"` switches to `Mode.JSON`: the response is still server-side guaranteed to be JSON *syntax*, but the schema moves into the system prompt and is validated client-side (with instructor's in-call repair re-asks on a mismatch, `schema_repairs`, one by default). If you observe repeated output running into `max_tokens` with `"schema"`, compare `"json"` on your own model, prompts, and schemas. This is a workload-dependent workaround, not a guarantee that repetition or truncation will stop. The trade is giving up server-side *schema* enforcement for an occasional repair round-trip. An unrecognized value raises at provider construction rather than silently falling back.

```python
configure_llm_client(LLMClientConfig(
    provider=Provider.VERTEX,
    gemini_structured_output="json",   # compare this mode on your workload
))
```

Per-call `model=` overrides the default, so "strong/small/current" model roles are the host's concern — resolve them to a model string and pass it at the call site. The library has no opinion about roles.

`reasoning_effort` controls provider "thinking"/reasoning tokens. Leave it `None` (the default) for the provider's own behaviour — the outbound request is byte-identical to omitting it. The setting belongs to the provider: set it on `LLMClientConfig` (e.g. `"lowest"`) for the registered provider, or pass `make_provider(..., reasoning_effort=...)` for a per-call one, which does not inherit the registered value. A call's `reasoning_effort=` overrides either for that call. Reasoning can consume the output-token budget.

Two portable values are translated per route. **`"disable"`** means thinking off: llmkit either sends the route's off control or raises `ReasoningEffortUnsupportedError` before anything is sent, on a model that cannot stop thinking. It never substitutes a lower effort that still reasons, so switching providers cannot silently change how much a call reasons. **`"lowest"`** means the least reasoning the route supports: off where the model can turn thinking off, else its lowest effort. Use it where you want "as little as possible" on any model. Both raise errors that name the model and say why; a `"disable"` refusal on a model with a lower effort suggests `"lowest"`. Other values pass through unchanged. Per route:

- **Google AI Studio and Vertex (Gemini).** `"disable"` sends `thinkingBudget: 0` on Gemini 2.x and raises on Gemini 3 and later (by LiteLLM's own Gemini-3 test, the one its transform uses) and on `gemini-2.5-pro`, which always think. `"lowest"` sends LiteLLM's lowest thinking level with thought summaries off on Gemini 3 and later, off on Gemini 2.x, and the minimum budget on `gemini-2.5-pro`. On Vertex, partner models (Claude, Llama, Mistral and the others LiteLLM sends away from its Gemini transform) are not covered: the value is forwarded unchanged, with `"lowest"` forwarded as `"disable"`.
- **OpenRouter.** llmkit sends OpenRouter's native `reasoning.effort` object. `"disable"` sends `"none"`, and raises on Gemini 3 and later and on `google/gemini-2.5-pro`; `"lowest"` sends `"minimal"` on those and `"none"` elsewhere. OpenRouter requests always carry `require_parameters` (see [OpenRouter: schema-honoring routing](#openrouter-schema-honoring-routing)), so an effort-carrying request is routed only to endpoints that support reasoning.
- **Anthropic and Bedrock.** `"disable"` sends `"none"`, and raises on models LiteLLM flags as always requiring thinking (such as Sonnet 5.5 and Opus 5.5); `"lowest"` sends `"low"` on those and `"none"` elsewhere. Unknown or unavailable model metadata permits the translation.
- **OpenAI.** `"disable"` omits the reasoning parameter for known non-reasoning models (including the default `gpt-4.1-mini`) and sends `"none"` where model capabilities establish support (for example, `gpt-5.1`). If the model cannot disable reasoning or its capabilities are unknown, it raises. `"lowest"` follows the same capability lookup; where off is unsupported it sends `"minimal"` or `"low"` when the model's metadata flags one (for example, `"minimal"` on `gpt-5`), and it raises everywhere else `"disable"` raises, so nothing is sent blind. For unknown capabilities, choose a provider-native effort value explicitly. Other OpenAI effort values pass through without capability lookup.
- **Cerebras.** `"disable"` sends `"none"`, and raises on gpt-oss models (including the default `gpt-oss-120b`), which cannot turn reasoning off; `"lowest"` sends `"low"` on gpt-oss and `"none"` elsewhere. Reasoning tokens count against `max_tokens` on both served models.
- **DeepSeek.** Both values send `"none"`, which turns thinking off on `deepseek-chat` and `deepseek-reasoner` alike.
- **Moonshot.** Both values send `"none"` on models LiteLLM marks as reasoning (including the default `kimi-k3.1-pro`), which turns thinking off. Moonshot accepts a literal `"disable"` but keeps thinking, so llmkit never forwards it unchanged. LiteLLM refuses `reasoning_effort` on any other Moonshot model before sending, so on a model its metadata lists without reasoning (the `moonshot-v1` family) both values send nothing, since that model does not think, and on a model the metadata does not list they raise. The default is listed in the map LiteLLM fetches at import and in the one bundled from LiteLLM 1.109.1, but not in the maps bundled with 1.104.0, 1.106.6, 1.108.0 (checked offline on 2026-12-04) or the 1.108.16 floor (checked offline on 2026-12-15), so on those releases with no network or `LITELLM_LOCAL_MODEL_COST_MAP=True` LiteLLM refuses any `reasoning_effort` on the default and both portable values raise. Other values pass through; `"minimal"`, `"low"`, `"medium"`, `"high"` and `"max"` were accepted.
- **Alibaba.** Both values send `"none"`, which turns thinking off. QwenCloud accepts `"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"` and `"xhigh"` and rejects anything else with a 400, a literal `"disable"` and `"max"` included; other values pass through for QwenCloud to accept or reject.
- **Ollama.** `"disable"` raises on gpt-oss models, which cannot turn reasoning off; on every other model llmkit sends the server's off control (`think: false`). The server is the authority there, and a model that cannot stop thinking may ignore it: `deepseek-r1:8b` returned reasoning with `think: false` (measured 2026-11-02). `"lowest"` sends `"low"` on gpt-oss and the off control elsewhere.
- **Third-party providers** that do not override `reasoning_kwargs` are not made strict: `"disable"` reaches LiteLLM unchanged, and `"lowest"` is sent as `"disable"`.

Do not assume either value eliminates reasoning tokens or prevents truncation; size `max_tokens` for the model you run.

Register the config with `configure_llm_client(LLMClientConfig(...))`. Calling it again replaces the registration, so a host that changes provider occasionally re-registers. `configure_llm_client(None)` clears the registration, after which a call without `provider=` raises `LLMClientNotConfiguredError`. Every call returns the previous registration (or `None` if there was none), so a test teardown can restore it with `configure_llm_client(previous)`. To switch one call, pass `provider=` on that call; see [Switching provider per call](#switching-provider-per-call).

### Service tier

Some providers sell more than one service tier for the same model: a cheaper, slower `flex` lane, a paid `priority` lane, or a faster output mode. `service_tier` asks for one. It is a client-wide default you can override per call, set in any of three places:

```python
configure_llm_client(LLMClientConfig(provider=Provider.OPENAI, service_tier="priority"))  # every call

await text_llm_call(prompt, feature="batch", model="gpt-5-mini", service_tier="flex")  # this call only
await text_llm_call(prompt, feature="chat", service_tier=None)  # this call asks for no tier
```

The per-call `service_tier` keyword wins over an `LLMCallOptions(service_tier=...)` field, which wins over the configured default: `LLMClientConfig.service_tier` for the registered provider, or `make_provider(..., service_tier=...)` for a provider you build and pass as `provider=`. An explicit `None` on the call or on the options asks for no tier and cancels a configured default; this is where the setting differs from `reasoning_effort`, whose `None` falls back to the configured value. A `Provider` member passed as `provider=` is built from the environment for that call, so it carries no configured tier; name the tier on the call or the options, or build the provider with `make_provider`. The default everywhere is `None`: no tier is asked for, and the request carries no tier argument.

The value is a string. Three names are portable and have a meaning on every shipped provider: `"default"` (the provider's standard lane), `"flex"` (its cheaper, slower lane) and `"priority"` (its paid faster lane). Any other string is the provider's own tier name. A value that is not a non-empty string or `None` raises `ValueError`, on the call or options when the call resolves them, and on `LLMClientConfig` at construction.

Each provider either forwards the value as written, translates it into its own request field, or refuses it before sending. A refusal raises `ServiceTierUnsupportedError`, naming the provider, model and value, before the call is logged, before the response cache is read, and before any request; a stream raises it on first iteration. It is a permanent error and is never retried. llmkit never sends a request without a tier you asked for, except that on Vertex `"default"` is sent as a request with no tier, which Vertex serves on the project's ordinary lane (see the Vertex bullet below). Per provider, at LiteLLM 1.109.1. The forwarded and translated rows were measured against the live providers on 2026-11-17, through llmkit's call functions, except Moonshot and Alibaba (unmeasured); the Vertex row was measured on 2026-12-15 at LiteLLM 1.113.5 and needs LiteLLM 1.112.0 or later. The refusals rest on LiteLLM's own behaviour, read and probed offline:

| Provider | `"default"` | `"flex"` | `"priority"` | Any other string |
|---|---|---|---|---|
| `OPENAI` | forwarded | forwarded | forwarded | forwarded |
| `OPENROUTER` | forwarded | forwarded | forwarded | forwarded |
| `DEEPSEEK` | forwarded, not confirmed | forwarded, not confirmed | forwarded, not confirmed | forwarded, not confirmed |
| `MOONSHOT`, `ALIBABA` | forwarded, not measured | forwarded, not measured | forwarded, not measured | forwarded, not measured |
| `ANTHROPIC` | translated to `standard_only` | refused before sending | translated to fast mode (`speed: "fast"`, no tier) on a model that offers it; refused before sending on any other | `"auto"` and `"standard_only"` forwarded; anything else refused before sending |
| `BEDROCK` | forwarded on LiteLLM's Converse route; refused on its invoke route | same as `"default"` | same as `"default"` | refused before sending, `"auto"` included |
| `GOOGLE` (AI Studio) | forwarded | forwarded | forwarded | forwarded, except `"auto"` in any letter case, refused before sending |
| `VERTEX` | sent with no tier on a Gemini model; refused on any other model | forwarded on a Gemini model; refused on any other model | forwarded on a Gemini model; refused on any other model | refused before sending |
| `CEREBRAS`, `OLLAMA` | refused before sending | refused before sending | refused before sending | refused before sending |

- **OpenAI and Bedrock decide per model.** llmkit forwards the portable names without checking the model, and a model that does not offer the tier answers with a 400. On OpenAI, `gpt-4.1-mini` accepted `"default"`, `"priority"` and `"auto"` and reported the tier it served (`"auto"` was served as `default`), but refused `"flex"` with a 400 (`Invalid service_tier argument`) that `gpt-5-mini` accepted and served as `flex`; a made-up name got a 400 listing OpenAI's own names. On Bedrock, Claude Haiku 4.5 accepted `"default"` and served it, and refused `"flex"` and `"priority"` with a 400 (`The provided service tier is not supported for this model`). On Bedrock, any other value is refused because LiteLLM sends `"auto"` as `"default"` and drops any other name without a word. Only LiteLLM's Converse route sends a tier: a model LiteLLM sends through its invoke route (older Mistral, Titan and Cohere ids, or an explicit `invoke/` id) is refused, because LiteLLM would refuse the argument there or, under a global `litellm.drop_params`, drop it.
- **OpenRouter forwards and reports the tier it served, which may differ from the one asked for.** On `google/gemini-3.1-flash-lite`, `"default"`, `"flex"` and `"priority"` were honoured and reported; `"auto"` and a made-up name were accepted and reported as `default`. On `openai/gpt-4.1-mini`, every value was accepted and reported as `default`.
- **DeepSeek accepted every value and reports no served tier**, so whether it honours one is not confirmed. **Moonshot and Alibaba** forward the value through LiteLLM unchanged, but have not been measured against the live API.
- **Anthropic's `"priority"` is fast mode, not Priority Tier.** Fast mode is a premium-priced, faster output lane on the Claude Opus models LiteLLM's model table marks `supports_speed` (an exact entry, such as `claude-opus-5-5` or `claude-opus-4-6`); on any other model, including the default `claude-sonnet-4-6`, `"priority"` is refused. Anthropic's Priority Tier, committed capacity bought in advance, is a different product, reached with Anthropic's own `"auto"`. `claude-opus-5-5` with fast mode was accepted and reported `fast`; `claude-sonnet-4-6` accepted `"auto"`, `"standard_only"` and `"default"` and reported `standard`. Anthropic has no flex tier. LiteLLM releases before the one that lists `service_tier` among the Anthropic route's parameters (including the former floor, 1.104.0) refuse the argument on this route, so llmkit refuses `"default"`, `"auto"` and `"standard_only"` there and names the upgrade; fast mode was also supported at that former floor. An offline capability probe on 2026-12-04 confirmed that 1.108.0 lists `service_tier` for the Anthropic route, and the same probe on 2026-12-15 confirms it for the 1.108.16 floor.
- **Vertex takes `"priority"`, `"flex"` and `"default"` on Gemini models, from LiteLLM 1.112.0.** That release is the first to send `"priority"` and `"flex"` to Vertex as the `X-Vertex-AI-LLM-Shared-Request-Type` request header; it sends `"default"` as a request with no tier. Measured live on 2026-12-15 at LiteLLM 1.113.5 on `gemini-3.1-flash-lite`, buffered and streamed: `"priority"` was served and reported as `priority`, and `"default"` was served and reported as `default`. Whether flex is offered depends on the location: in `global` `"flex"` was served and reported as `flex`, and in `us` Vertex answered it with a 400 (`Flex API is not supported for project: … or selected region.`), which llmkit does not check for and passes on to you. On Vertex `"default"` means the lane the project gets for an ordinary request; whether a project with Provisioned Throughput serves it from that capacity is not measured, and LiteLLM reports any traffic type other than priority and flex as `default`. A direct LiteLLM call at 1.112.0, streamed in `us` the same day, was also served and reported as `priority`. LiteLLM prices Vertex Gemini by tier, so a priority or flex call's `approximate_cost` is at that tier's rate; at LiteLLM 1.112.0 and 1.113.5 a streamed call's usage carried that tier-priced cost (measured 2026-12-15). Refused before sending: every value under a LiteLLM older than 1.112.0, which sends the tier in the request body in a form Vertex answered with a 400 (`Invalid value at 'service_tier'`, measured 2026-11-17), with a message naming 1.112.0 as the release to upgrade to; every value on a model LiteLLM does not send through its Gemini transform (partner models such as Claude, on which LiteLLM refuses the argument, and Gemma, Model Garden and legacy ids, which are unmeasured) and on a tuned Gemini endpoint (`gemini/<endpoint id>`, also unmeasured); and any other value, because LiteLLM drops `"auto"` and `"unspecified"` without a word, sends `"standard"` and `"standard_only"` with no tier, and refuses any other name.
- **Google AI Studio refuses `"auto"`** because LiteLLM sends it as `"priority"`, a paid tier you did not name. `"default"`, `"flex"` and `"priority"` were honoured and reported; a made-up name got a 400. LiteLLM lower-cases the value on the wire, which is not a different tier; the record keeps what you wrote.
- **Cerebras and Ollama take no tier**; LiteLLM refuses the argument on both routes.

**The setting is the only supported way to ask for a tier.** A provider whose `completion_kwargs()` returns a top-level `service_tier` (a hand-written subclass that adds one, as hosts did before this setting existed) raises `ServiceTierUnsupportedError` naming the setting, before any request, whether or not the setting is also given. A value nested in `extra_body` is not inspected. A provider you write yourself on `BaseProvider` forwards the setting as the flat `service_tier` argument unless it overrides `service_tier_kwargs(tier, model)`, which returns the request arguments for a tier or calls `self.refuse_service_tier(tier, model, reason)`; a provider that does not subclass `BaseProvider` gets the flat argument, and its configured default is its own `service_tier` attribute when that is a non-empty string (none otherwise).

The call record keeps the tier you asked for, as you wrote it, beside the tier the provider reported serving; see [the record fields](#logging-agent-readable-by-default). The tier is not part of the [response cache](#response-cache) key.

### Switching provider for a whole program

With `model` unset and the key in the provider's own environment variable, a
program-wide switch is the `provider=` field alone:

```python
configure_llm_client(LLMClientConfig(provider=Provider.ANTHROPIC))  # was Provider.OPENROUTER
```

A pinned `model` is a second edit, because model ids are spelled per route.
Other pinned fields depend on the direction:

- Moving to Bedrock, Google's Agent Platform, or Ollama means removing
  `api_key`, which those three reject; Bedrock and the Agent Platform also
  reject `base_url`. Bedrock adds `aws_region_name` and the
  `bedrock` extra; Google's Agent Platform adds `vertex_project` and
  `vertex_location` and the `vertex` extra. These can also come from the
  environment, as described above, but the Agent Platform's default model needs
  `vertex_location` (or `VERTEXAI_LOCATION`) set to `global`, `us`, or `eu`.
- Moving away from them means removing the fields only they read:
  `aws_region_name`, `vertex_project`, and `vertex_location`.
- A non-default `gemini_structured_output` must go whenever the new route is
  neither `GOOGLE` nor `VERTEX`.
- Any switch between key-authenticated routes means removing or changing a
  pinned `api_key` or `base_url`, and so does a pinned `base_url` on a switch to
  or from Ollama. These routes accept the fields, so a stale key or endpoint is
  not rejected; it goes to the new vendor. Keeping each key in its provider's
  own environment variable avoids this.

**Running the same model on another route.** Use the vendor's own id on the
direct route and the platform's own id on Bedrock and Google's Agent Platform.
OpenRouter ids are `<vendor-slug>/<name>`, and the name sometimes differs from
the vendor's own (Claude versions use dots), so take it from
[OpenRouter's model list](https://openrouter.ai/models). The "On OpenRouter"
column of the [default-model table](#configuration) gives it for each default:
`model="claude-sonnet-4-6"` on `ANTHROPIC` is
`model="anthropic/claude-sonnet-4.6"` on `OPENROUTER`, and Cerebras's
`gpt-oss-120b` sits under its author, `openai/gpt-oss-120b`. Bedrock's
inference-profile ids do not carry to other routes, and Ollama's local models
have no hosted twin.

What llmkit decides changes with the provider, not with the model's name: the
new route brings its own structured-output mode, its own translation of
`reasoning_effort` (`"disable"` raises on a model that cannot stop
thinking, and `"lowest"` maps to a different native value per route, as
described above), and its own rate-limit budget, because budgets are per provider. A
switch to a compatible endpoint through the same provider class, by passing a
`base_url`, is a switch of route too and gets [its own budget](#one-budget-per-endpoint). The
numbers that budget runs under are the destination's `configure_rate_limit`
override if you gave it one, and the shared default `policy` otherwise, so a
switch to a provider without an override inherits the default you tuned rather
than the old account's override; `get_rate_limit_policy(Provider.X)` shows which
(pass the built provider instead of the member when it has a `base_url` of its own). To
confirm a switch before the first call, run `describe_llm(config)` (from
`llmkit.providers`). It builds the provider, so a missing key, a missing extra,
or a rejected field raises there. It reports the provider and model the calls
will use, and the decisions that travel with the switch: the structured-output
mode (`instructor_mode`), whether the schema is sent strictly
(`strict_json_schema`), whether a structured answer must arrive in one tool call
(`single_tool_call_per_schema`), whether the route accepts `tool_choice`
(`supports_tool_choice`), and whether it composes tools with a schema
(`compose_tools_schema`):

```python
from llmkit.providers import LLMClientConfig, Provider, describe_llm

info = describe_llm(LLMClientConfig(provider=Provider.DEEPSEEK))  # key from DEEPSEEK_API_KEY
print(info.provider_name, info.model, info.instructor_mode)  # DeepSeek deepseek-chat Mode.JSON
```

A per-call provider is described the same way, by passing what the call passes
as `provider=`: `describe_llm(provider=Provider.ANTHROPIC)` builds the provider
a call with `provider=Provider.ANTHROPIC` uses, from its environment variables
and default model, and `describe_llm(provider=make_provider(...))` describes
that instance as built. It accepts only llmkit's own provider classes; a
provider you define yourself, a subclass included, raises `TypeError`, and its
decisions are its own `instructor_mode`, `strict_json_schema`,
`single_tool_call_per_schema` and `supports_tool_choice` properties.

The snapshot does not check everything a call will do. It does not resolve the
routed model id, so a doubled prefix such as `"anthropic/claude-sonnet-4-6"` on
`ANTHROPIC` is reported unchanged. It reports decisions made per route, not per
model: Anthropic can still refuse a compose call for a model it cannot compose
with, and the translation of `reasoning_effort="disable"` and `"lowest"` depends
on the model.

### Switching provider per call

A call takes `provider=` the way it takes `model=`: one argument sends that call
to another provider and leaves the registered config alone. A `Provider` member
is built for that call from the provider's environment variables and its own
default model:

```python
from llmkit import Provider, structured_llm_call_sync

result = structured_llm_call_sync(
    prompt,
    output_schema=MyModel,
    feature="summarize",
    provider=Provider.ANTHROPIC,  # key from ANTHROPIC_API_KEY
)
```

When the call needs its own key, model or other knob, build the provider with
`make_provider` and pass the instance instead, with no `LLMClientConfig` and no
module-level config source: `provider=make_provider(Provider.ANTHROPIC,
api_key=key)`. A provider name as a plain string
(`provider="anthropic"`) raises `TypeError` naming the member to pass. A member
whose key or extra is missing raises that error before the first attempt; the
call never falls back to the registered provider.

**Comparing vendors side by side.** Because each call names its own provider,
one program can send the same prompt to several vendors and keep every answer.
No `configure_llm_client(...)` is needed when every call passes `provider=`:

```python
import asyncio

from llmkit import LLMProviderInterface, Provider, make_provider, structured_llm_call

# Each key comes from its provider's own environment variable.
contenders: dict[str, Provider | LLMProviderInterface] = {
    "anthropic": Provider.ANTHROPIC,
    "openai": Provider.OPENAI,
    "gemini": Provider.GOOGLE,
    "claude-via-openrouter": make_provider(
        Provider.OPENROUTER, model="anthropic/claude-sonnet-4.6"
    ),
}

async def compare(prompt: str) -> dict[str, Summary]:
    answers = await asyncio.gather(*(
        structured_llm_call(prompt, Summary, feature="compare", label=name, provider=p)
        for name, p in contenders.items()
    ))
    return dict(zip(contenders, answers, strict=True))
```

Each call keeps its own provider's structured-output mode, reasoning
translation, rate-limit budget, circuit breaker (when enabled), and log
identity, so one vendor's rate limit or open breaker never slows the calls to
another, and the `label` tells the records apart. Budgets are keyed by provider, not by credential: two
`make_provider(Provider.OPENAI, api_key=...)` instances with different keys
share one OpenAI budget (an instance built with a `base_url` on another host
is [its own route](#one-budget-per-endpoint) and has its own). With a [response cache](#response-cache) installed they
also share cached answers, because the cache key leaves credentials out, so pass
`cache=False` when comparing accounts or run-to-run variation.

These providers do not inherit the registered config's `reasoning_effort`; pass
it to `make_provider` or on the call. A member passed per call is built after
llmkit imports LiteLLM, which loads a `.env` file, so it finds a key kept there
on every call. `make_provider` reads each key when it runs, and llmkit sees a
`.env` file only once its first call imports LiteLLM, so a host that builds
providers with `make_provider` before its first call and keeps its keys in
`.env` loads the file first (for example with python-dotenv's `load_dotenv()`).

`make_provider` takes the same knobs as `LLMClientConfig`, and — like
`build_provider` — **rejects** any that the selected provider does not read
rather than silently dropping them: `base_url` for Bedrock or Google's Agent Platform (whose
endpoints derive from region/location), `api_key` for Ollama or Bedrock or Google's Agent Platform
(which authenticate via their ambient AWS/Google chains), `aws_region_name` for
anything but Bedrock, and so on. Pass only the fields the provider uses. Leave
`model` unset to inherit the provider's own default; the assembled LiteLLM id is
always well-formed (e.g. `anthropic/claude-sonnet-4-6`).

**A fully per-call host needs no global config at all.** If you pass `provider=`
on *every* call, you don't have to call `configure_llm_client(...)` — there is no
global source to register, the call runs on the per-call provider alone, and the
log records that provider as the effective one. The "configure once globally" and
"provide per call" models are independent: use either, or mix them (a registered
default for the calls that do not care which vendor answers, and `provider=` on
the calls that do). A call that passes *neither* a
per-call `provider=` nor a registered global config raises
`LLMClientNotConfiguredError` before its first attempt, naming both remedies.
The class subclasses `RuntimeError`.

**A config resolved late or per context.** `configure_llm_client` also accepts
a zero-argument callable that returns an `LLMClientConfig`. llmkit calls it on
every provider construction, so it suits a host whose settings reload at
runtime or whose config depends on context, such as a tenant chosen per
request:

```python
configure_llm_client(lambda: settings.current().llm_config)
```

To build from a full config instead, use `build_provider(config)`:

```python
from llmkit import build_provider, LLMClientConfig, Provider

provider = build_provider(LLMClientConfig(provider=Provider.OPENAI, api_key=key))
```

`LLMClientConfig.model` is optional. When it is `None` (or empty), the provider
falls back to its own built-in default model rather than emitting a broken
`"<prefix>/"` id.

#### Naming: `get_*` reads, `build_*` / `make_*` construct

The accessor verbs are split by intent:

- `build_provider(config)` / `make_provider(...)` **construct** a provider —
  from a config, or from raw credentials.
- `describe_llm(config)` or `describe_llm(provider=...)` (importable from
  `llmkit.providers`) and
  `get_rate_limit_config()` **read** effective state — a snapshot for
  display/telemetry; they construct nothing you keep.

### OpenRouter: schema-honoring routing

OpenRouter is a *router* — it forwards your request to one of several **serving
providers** behind each model. There's a sharp edge for structured output:
`structured_outputs` is a **model-level** capability, but the strict
`response_format` is actually enforced by the *serving* endpoint the request
lands on. A model can advertise the capability while one of its endpoints quietly
ignores the schema and returns free-form JSON — which then surfaces only as a
confusing downstream validation failure, with nothing pointing at routing as the
cause.

`OpenRouterProvider` defends against this **by default**: it sets OpenRouter's
[`provider.require_parameters`](https://openrouter.ai/docs/features/provider-routing#requiring-providers-to-support-all-parameters)
routing preference, so a request only lands on a serving endpoint that honors
*every* parameter sent — including the structured `response_format` and native
`reasoning` control when configured. The trade-off
is that restricting routing to capable endpoints can in principle reduce
availability or shift cost. There is no switch to turn it off: whether your
schema is enforced is a correctness decision, and an endpoint that ignores it
fails silently and far from the cause. A host that knowingly wants wider routing
can subclass `OpenRouterProvider` and override `completion_kwargs`. A request
that no endpoint can serve because of a parameter fails with a 404, "No
endpoints found that can handle the requested parameters"; when the request
carried a `temperature`, llmkit re-issues it once without one, as for any
[refused temperature](#provider-default-sampling-temperaturenone).

**The strict upgrade is skipped for schemas OpenAI-served endpoints reject.**
OpenRouter's structured outputs are advisory unless the schema is sent with
`strict: true`, so llmkit upgrades a structured request to strict where the
schema allows it. It leaves the request non-strict when any nested object is
open or any object leaves a property out of `required` (a field with a
default). Measured on 2026-11-02, OpenAI-served endpoints answered HTTP 400 to
both shapes under strict and validated them sent non-strict. llmkit validates
every answer locally either way.

## Retries

Two retry layers, kept deliberately separate: llmkit's own [automatic
retries](#automatic-retries-on-by-default) across attempts, and
[instructor's in-call schema repair](#instructors-in-call-schema-repair) within
one attempt.

### Automatic retries, on by default

Every call function (`structured_llm_call`, `structured_llm_call_sync`, `text_llm_call`, `text_llm_call_sync`, `text_llm_call_stream`, `text_llm_call_stream_sync`, `tool_llm_call`, `tool_llm_call_sync`, `tool_llm_call_stream`, `tool_llm_call_stream_sync`, `decision_llm_call`, `decision_llm_call_sync`) retries transient provider errors on its own. **`RetryPolicy.max_attempts` is the total ceiling on outer attempts, including the first: three by default, and `1` means no outer retry.** Every attempt counts, whatever failed. Validation failures have an additional, smaller allowance inside that ceiling:

- **Transport errors** (`LLM_TRANSPORT_ERRORS`: curated rate-limit, transient server, network and timeout classes, plus `ProviderFailureError` for demonstrated native failure reasons) may retry while the overall ceiling permits. A timed-out request gets a fresh per-request `timeout` on the next attempt. This is class-based classification, not a promise to retry every HTTP 5xx error.
- **Schema-validation errors** (`LLM_SCHEMA_ERRORS`: llmkit's `StructuredOutputError`, pydantic `ValidationError`, instructor `InstructorRetryException`) may cause at most `validation_max_attempts - 1` retries, **one by default**. Those retries still fit inside `max_attempts`; a transport error between validation failures does not reset the allowance. The retry layer unwraps instructor errors before classifying them: a wrapped transport error does not consume the validation allowance, and a wrapped permanent error such as 401/400/403 fails immediately.
- **Tool-argument errors** (`LLM_TOOL_ERRORS`: `ToolArgumentError`, raised for a tool round in which every requested call is malformed) use the same validation-retry allowance within the overall ceiling in `tool_llm_call` and `tool_llm_call_sync`, with or without `output_schema=`, and in `tool_llm_call_stream` and its sync form while nothing has been yielded — see the streaming caveat below. Re-asks attach the rejected calls and validation errors when every call has an id and tool name. The allowance applies whatever `validation_retry_on` lists; opt out with `validation_max_attempts=1`, `max_attempts=1` or `NO_RETRY`.
- **Output-limit truncations** (`LLM_OUTPUT_LIMIT_ERRORS`: llmkit's own `OutputLimitError`, raised when any completion, including a tool turn, is cut off by the output-token limit, `finish_reason='length'`) get **zero budget**: a re-ask with an identical token budget can only truncate again (the motivating production failure was a degenerate repetition loop that burned to the provider's 65k-token ceiling on the original ask *and* on every blind re-ask, turning a seconds-long call into minutes of doomed generation). The error carries `model` / `max_tokens` / `completion_tokens`, `usage` and `approximate_cost` (the truncated attempt was still paid for), plus `diagnostics` — the partial answer text, finish reason and token counts, also written to the call's YAML log (see [Logging](#logging-agent-readable-by-default)). A truncation does not say *why* it happened: the answer may legitimately need more room, the model may be repeating itself, reasoning may have consumed the budget (`completion_tokens` can include reasoning tokens), or the prompt may lack the evidence to finish. Read the partial text before raising the cap or retrying. Fail-fast is the default; an explicit `retry_on` listing the type opts back into retries — except that a text stream which has already yielded text is never replayed (see the streaming caveat below).
- **Content filters** (`LLM_CONTENT_FILTER_ERRORS`: `ContentFilterError`) get **zero budget** by default. The error carries the mapped and native reason, filtered text, model and reported usage; an explicit `retry_on` naming it opts into retries.
- **Backpressure** (`LLM_BACKPRESSURE_ERRORS`: llmkit's own `CircuitOpenError`, raised by the opt-in [circuit breaker](#circuit-breaker)) also gets **zero budget**: re-asking a circuit already known to be open is doomed by construction.

The output-limit, content-filter and backpressure subsets are fail-fast *defaults*, not prohibitions: a caller that genuinely wants the retry opts back in by listing `OutputLimitError`, `ContentFilterError` or `CircuitOpenError` explicitly in a `retry_on`. Programming errors (e.g. `TypeError`) are outside the recoverable set and propagate immediately, never retried. So do the permanent configuration errors llmkit raises before sending anything, such as `ReasoningEffortUnsupportedError` for a reasoning setting the model cannot honour and `ServiceTierUnsupportedError` for a [service tier](#service-tier) the route cannot honour or one found in a provider's `completion_kwargs()`, and `DecisionRouteUnsupportedError` for a decision call on a route that does not serve decisions; they are in no `LLM_*_ERRORS` tuple, and retrying cannot make a route accept the setting. A decision call's `DecisionRefusedError` is in no tuple either, so the default policy does not retry it; a `retry_on` that lists it opts in (see [Decision calls](#decision-calls)). Each attempt is its own logged call, so `data/llm-logs/` shows one record per attempt.

**An attempt is not a provider-request or spending cap.** Instructor may issue
`schema_repairs` schema-repair requests within a structured attempt (one by
default); a refused temperature can cause one re-issue; the provider SDK can
also retry internally. For example, with the defaults persistent malformed
JSON can make two outer attempts with two instructor requests each, four
requests in total; `schema_repairs=0` makes it two. The outer ceiling does not bound money
or elapsed time: rate-limit waits, retry sleeps, logging and cache waits are
separate, and each provider round trip receives its own `timeout`.

**`LlmkitError` is the base of every exception llmkit defines**, from `TransientProviderError`, `ServiceUnavailableError` and `CircuitOpenError` to configuration errors such as `LLMClientNotConfiguredError`; `except LlmkitError` catches anything llmkit itself raises, including `StructuredOutputError` and `UnsupportedSchemaError`; an `on_result` hook that returns a value raises a plain `TypeError`. It does not catch third-party transport errors or instructor's `InstructorRetryException` around one, and it must not go in a `retry_on`, where it would re-enable retries for the zero-budget subclasses.

**`LLM_RECOVERABLE_ERRORS` is the single catch-set for transient failures** — the union of `LLM_TRANSPORT_ERRORS`, `LLM_SCHEMA_ERRORS`, `LLM_TOOL_ERRORS`, `LLM_OUTPUT_LIMIT_ERRORS`, `LLM_CONTENT_FILTER_ERRORS` and `LLM_BACKPRESSURE_ERRORS`. Keep using it in `except` clauses; the split only changes how the *retry layer* budgets them. One note on the 503 case: so that `import llmkit` doesn't pay LiteLLM's multi-second import cost, litellm's own 503 class (`litellm.exceptions.ServiceUnavailableError`) is never imported eagerly — instead, llmkit re-raises every litellm-native 503 at its transport boundary as llmkit's own **`ServiceUnavailableError`**, a plain member of `LLM_TRANSPORT_ERRORS`, so `except LLM_RECOVERABLE_ERRORS:` genuinely catches it. It carries `provider`, `model`, `status_code` (always 503), and the original `response` (so a server `Retry-After` stays honoured), with the original litellm error on `__cause__`. Around llmkit calls, catch `llmkit.ServiceUnavailableError` (or the documented tuple), not litellm's class; the raw litellm class still *classifies* as transport in `isinstance` checks — e.g. your own litellm call wrapped in `with_retries` — via a lazy stand-in resolved once litellm is loaded.

**Mapped 500, 502 and 529 gaps become `TransientProviderError`.** At the same
provider boundaries, llmkit normalizes an `openai.APIError` (including LiteLLM's
subclasses) carrying one of these integer statuses when it is not already in
the transport set. The new type belongs to both `LLM_TRANSPORT_ERRORS` and
`LLM_RECOVERABLE_ERRORS`. Already recognized transport errors retain their
types, and native 503s keep the `ServiceUnavailableError` behavior above.
Permanent 400/401/403 errors, other uncovered statuses such as 520, and
programming errors are unchanged; this does not make every HTTP 5xx retryable.

`TransientProviderError` carries the available mapped `status_code`, `provider`,
`model`, original `response` and numeric `retry_after`, with the original error
on `__cause__`. A numeric directive still takes precedence over response
headers. These are the details LiteLLM supplied, not reconstructed wire
evidence: its mapping may already have changed a status or discarded headers.
Structured calls retain instructor's outer `InstructorRetryException`; llmkit
unwraps it for classification and retry timing. Streams normalize both opening
and iteration failures, subject to the no-replay rule below.

### Backoff and `Retry-After`

All eligible retries use bounded **full-jitter** backoff: the sleep before retry *n* is a random delay in `[0, min(backoff_base_seconds * 2**(n-1), max_backoff_seconds)]`, with the per-sleep cap (`max_backoff_seconds`) defaulting to 30s. The retry number increases across transport and validation failures; switching failure classes never resets the backoff. The ceiling stays bounded however large the retry number grows.

`RetryPolicy` validates its budgets at construction and raises `ValueError` outside their domains: `max_attempts` and `validation_max_attempts` must be positive integers (not a bool, and not a float such as `3.0`); `backoff_base_seconds` must be a finite number of zero or more (`0` disables the computed backoff); `max_backoff_seconds` and `retry_after_cap` must be finite and positive. NaN, infinity and bools are refused for all five.

**`Retry-After` is honoured first.** When a retried provider error carries a `Retry-After` (a header — delta-seconds, `retry-after-ms`, or an HTTP-date — or the SDK's numeric attribute), the backoff waits *that* duration instead of the computed exponential, capped at `RetryPolicy.retry_after_cap` (default 60s) so a hostile value can't wedge a call, plus a random jitter of up to `backoff_base_seconds` so a fan-out doesn't retry in lockstep. The sleep can therefore exceed the cap by up to `backoff_base_seconds`; with a base of 0 it is exactly the capped server value. It is read from the *unwrapped* provider error, so a structured call honours it too, and it is honoured even when `backoff_base_seconds` is 0 (a server directive, not opt-in backoff); absent a header, the exponential is used unchanged. A value that parses to NaN or infinity is skipped like an unparseable one: the next source is read (the attribute, then `retry-after-ms`, then `retry-after`), and with none left the computed exponential runs; it is never clamped to the cap.

### Tuning or opting out per call

Pass `retry=` to any call function:

```python
from llmkit import structured_llm_call, RetryPolicy, NO_RETRY

# Opt this one call out of automatic retries (e.g. latency-sensitive):
result = await structured_llm_call(
    prompt="Summarize the attached report.",
    output_schema=Summary,
    feature="reports",
    label="exec_summary",
    retry=NO_RETRY,
)

# Or tune the budget / backoff for this call:
result = await structured_llm_call(
    prompt="Summarize the attached report.",
    output_schema=Summary,
    feature="reports",
    label="exec_summary",
    retry=RetryPolicy(max_attempts=5, backoff_base_seconds=1.0),
)
```

**Custom-policy compatibility:** `retry_on` matches the normalized type only;
it does not follow `TransientProviderError.__cause__` to match the original
provider type. A policy naming only `litellm.BadGatewayError`, `litellm.APIError`
or `openai.APIError` must include `TransientProviderError` to retry newly
normalized failures. For example, `RetryPolicy(retry_on=(TransientProviderError,))`
selects these transport failures; import the class from `llmkit`. An empty tuple
or an unrelated type excludes them. The default transport policy already
includes the new class.

**Streaming caveat:** `text_llm_call_stream`, `tool_llm_call_stream` and their sync forms can only retry a transient failure that happens *before the first item reaches the caller*. Once anything has been yielded, a mid-stream error propagates unretried — a partially-consumed stream can't be safely restarted. The tool stream re-asks an all-malformed round within the validation allowance and overall ceiling only when that round yielded nothing; no policy permits replay after an item was yielded. See [Streaming a tool turn](#streaming-a-tool-turn).

### Wrapping your own work: `with_retries()`

**`with_retries()`** (imported from `llmkit.retry`; see [`retry.py`](src/llmkit/retry.py)) wraps an awaitable factory representing your own unit of work. It accepts the same `RetryPolicy` and defaults as the call functions: an overall ceiling of three attempts, at most one validation-caused retry, and immediate propagation of permanent or programming errors. Pass `policy=NO_RETRY` for one pass, or supply a custom policy; the former scalar retry keywords are no longer accepted.

Normalization belongs to llmkit's provider boundaries. An independent raw
LiteLLM call inside `with_retries` does not pass through them: it retains its
raw exception types and receives only the wrapper's class-based retry policy.

```python
from llmkit.retry import with_retries
from llmkit import RetryPolicy

result = await with_retries(
    lambda: do_some_work(),
    policy=RetryPolicy(max_attempts=5, backoff_base_seconds=1.0),
)
```

Wrap a `retry_progress_callback(...)` scope around the work to observe failures before another attempt. Its `attempt` and `max_attempts` describe the overall outer count, not a separate failure-class counter.

A `RetryProgressCallback` is invoked once per non-final failed attempt with keyword arguments `label`, `attempt`, `max_attempts`, and `error`:

```python
def on_retry(*, label: str, attempt: int, max_attempts: int, error: BaseException) -> None:
    print(f"{label}: attempt {attempt}/{max_attempts} failed: {error}")
```

> **Don't double-wrap the call functions.** They already retry internally, so `with_retries(structured_llm_call, ...)` would otherwise multiply the budgets (the `3 × 3 = 9` trap). `with_retries` guards against this — it detects an active llmkit retry loop **owned by the current `asyncio` task** and collapses the inner layer to a single pass (warning once), so the budgets don't multiply. The task scoping bounds the guard to the pattern it warns about: a nested loop awaited inline in the same task, whose failure really does propagate out to the outer loop. A *distinct* llmkit call that merely inherited the scope across a task boundary keeps its full retry budget — an `on_result` hook calling `structured_llm_call_sync` / `text_llm_call_sync` (the sync bridge drives the coroutine as a new task on llmkit's persistent loop), or a call spawned with `asyncio.create_task` from inside an attempt. To drive retries entirely from your own wrapper instead, opt the inner call out with `retry=NO_RETRY`. Either way the call joins the loop's logical call: each pass's record carries the same `call_id` and the next `attempt`. A pass that fails with an ordinary error records `retry: null`, because your loop, not the call's, decides whether to try again, so find a failed call by its highest `attempt`. With a [response cache](#response-cache) configured, every pass after the first skips the cache lookup, so a pass your code re-runs because it rejected the previous answer gets a new sample rather than the stored one.

### instructor's in-call schema repair

instructor re-asks the model to fix malformed JSON *within a single call*, before any `StructuredOutputError` reaches the retry layer. **`schema_repairs` sets how many re-asks one outer attempt may make: one by default (`DEFAULT_SCHEMA_REPAIRS`), so at most two sends per attempt.** Pass it to `structured_llm_call` or `structured_llm_call_sync`, or set it on `LLMCallOptions`; it counts re-asks after the first send, so `schema_repairs=0` sends once per attempt. Zero does not disable validation: a malformed answer still raises `StructuredOutputError` and draws on the policy's validation allowance. Anything but a non-negative `int` (a `bool`, a float such as `1.0`, a negative value) raises `ValueError` before any request, the rule `RetryPolicy` applies to its attempt counts. The re-ask fires for a **genuine parse failure only**: malformed JSON, a Pydantic `ValidationError`, or instructor's own `ResponseParsingError` (e.g. a blocked Gemini `Mode.JSON` response). instructor's async validators (`async_field_validator`, `async_model_validator`) are not supported: no lane runs them, so llmkit refuses a schema that declares one with `UnsupportedSchemaError` before any request (llmkit requires instructor 1.17.0 or later). A response with no choices gets no in-call re-ask; it raises `StructuredOutputError` and is re-asked on the validation budget. Every other failure is declined by instructor's in-call loop, so instructor adds no repair request: a transport failure (429/5xx/network) leaves the rate-limiter slot immediately and is retried by the automatic layer, with backoff and `Retry-After` honoured, rather than being re-sent inside the same slot with neither; a permanent failure (401/400/403) fails fast with no in-call duplicate; and a filtered or provider-failed completion is classified before parsing and spends no repair re-ask; a completion **truncated by the output-token limit** is never re-asked (the re-ask would run on the identical budget and can only truncate again) and surfaces immediately as `OutputLimitError`. This stays **separate** from the automatic layer: instructor repairs within one outer attempt. The policy permits at most `validation_max_attempts - 1` validation-caused outer retries (one by default), always within `max_attempts`. Refused-temperature re-issues and SDK retries can add requests independently of instructor's repair. The tool-calling lane, including `tool_llm_call` with `output_schema=`, has no in-call repair and ignores `schema_repairs`.

Four limits apply to a larger allowance. The rate limiter takes one slot and one requests-per-minute token per outer attempt, whatever the number of repair sends, so a high allowance can exceed a provider's request rate limit; token usage is debited as the attempt's total. The call record's `usage` and `approximate_cost` total every send in the attempt. The response cache does not key on `schema_repairs`, so a cached answer, or one shared by an identical request already in flight, is returned whatever the allowance. The live provider suite exercises one re-ask; allowances above one are verified offline only.

### Re-rolling on a semantically-bad result

A response can pass the schema and still be *wrong* — an empty register, a citation that doesn't resolve, a total that doesn't reconcile. Rather than hand-rolling an LLM-then-validate-then-re-roll loop around the call, pass an `on_result` hook: it's called with each attempt's result, and raising `ResultValidationError` from it **rejects** that result and re-rolls the call.

```python
from llmkit import structured_llm_call, ResultValidationError

def _must_have_findings(report: Report) -> None:
    if not report.findings:
        raise ResultValidationError("empty report — re-roll")

result = await structured_llm_call(
    prompt, Report, feature="reports", on_result=_must_have_findings,
)
```

The re-roll uses the **validation allowance** (`RetryPolicy.validation_max_attempts - 1`, one by default) inside the overall `max_attempts` ceiling — the same allowance a schema failure uses, so a deterministically-bad result cannot spend the full ceiling on doomed re-asks. When the budget is exhausted the last `ResultValidationError` propagates. Each attempt — including a rejected one — is its own logged call, so `data/llm-logs/` shows the rejected response alongside the error.

`on_result` is available on `structured_llm_call` and `text_llm_call`, and on both sync wrappers (`structured_llm_call_sync`, `text_llm_call_sync`); the text-path hooks receive the response *text*. It is *not* part of `LLMCallOptions` — like `feature`, it stays a conscious per-call choice.

The hook may be an `async def` function; llmkit awaits it. It must return `None`: any other return value raises `TypeError`, because a hook written as a predicate (`lambda r: bool(r.findings)`) would otherwise accept every result. The parameter's type says so, so a type checker flags such a hook. On a cache hit, an exception the call would re-roll on (`ResultValidationError`, or one in the policy's `validation_retry_on` such as a pydantic `ValidationError`) makes the hit a miss; any other exception propagates without a provider request.

The hook runs inside the call, on the event loop the call runs on, so keep it quick and non-blocking. A hook that blocks stalls that whole loop. For the sync wrappers that loop is llmkit's own, which every concurrent sync call shares, so a blocking hook in one sync call delays all the others, not only its own. A hook running on llmkit's own loop cannot iterate a sync stream form: there it raises `RuntimeError` instead of deadlocking.

## Testing your app with a fake transport

`llmkit.testing` lets your own tests answer llmkit's calls without a provider. Install a fake, and every call made while it is in place reaches the fake instead of the network. Decision calls have their own fake; see [Faking a decision call](#faking-a-decision-call). Everything around the provider round trip still runs: option merging, the response cache, the rate limiter and circuit breaker, retries, schema parsing and in-call repair, tool-argument parsing, and the call log.

```python
from llmkit import LLMClientConfig, Provider, configure_llm_client
from llmkit.testing import FakeToolCall, Reply, TransportRequest, install

# A provider must still be configured; Ollama needs no key. The call returns
# the previous registration; configure_llm_client(previous) restores it, and
# configure_llm_client(None) clears the registration altogether.
previous = configure_llm_client(LLMClientConfig(provider=Provider.OLLAMA, model="test"))

def fake(request: TransportRequest) -> Reply:
    if request.feature == "health":
        return Reply.text("ok")
    if request.kind == "structured":
        return Reply.json(Summary(title="t", bullets=["b"]))
    if request.kind in ("tool", "tool_stream"):
        return Reply(tool_calls=[FakeToolCall("search", {"query": "llmkit"})])
    return Reply.text("hello there")

with install(fake) as transport:        # `async with` works too
    run_the_app()
print(transport.requests)               # every request the fake answered
configure_llm_client(previous)          # put back whatever was registered before
```

The fake is a plain function or a coroutine function. It receives one frozen `TransportRequest` per provider round trip, carrying:

- **identity:** `feature`, `label`, `kind` (`"structured"`, `"text"`, `"tool"`, `"text_stream"` or `"tool_stream"`), and the `call_id` and `attempt` the call log records, so a retried call reaches the fake once per attempt;
- **inputs:** `prompt` as snapshotted when execution began, `messages` as sent (structured output may add schema instructions or failed answers; tool repair adds the rejected round and its errors), `output_schema`, `tools` and `tool_choice`, and `repair`, which marks a structured call's in-call schema repair or a tool re-ask, buffered or streamed, carrying repair history;
- **effective settings:** the routed `model`, `provider`, `temperature`, `max_tokens`, `reasoning_effort` and `timeout`.

It never carries credentials or provider-native request settings. Its prompt,
prepared messages and tool parameter schemas are detached from the call's
private baseline, transport working data and log history. Mutating a fake's
request cannot change later retries. The frozen dataclass does not make its
nested data immutable.

A `Reply` answers every kind. `Reply.text(...)` gives text, and `Reply.json(model_instance)` gives the instance's JSON (`model_dump_json(by_alias=True)`). That is a re-serialization, so a model whose dump cannot be read back (computed fields with `extra="forbid"`, a serialization-only alias, an excluded required field) or whose validator transforms its input does not give back the same answer; send the JSON the model would send with `Reply.text`. `Reply(no_choice=True)` answers a buffered call with a response that has no choices, which a structured call, and a tool call with `output_schema=`, raises as `StructuredOutputError`; a text call and a plain tool call treat it as an empty answer. Raw JSON and raw tool arguments (`FakeToolCall("add", '{"left": 1')`) run the real parsing, repair and malformed-call handling. A streaming call splits the text into word-sized deltas, or uses `chunks=[...]` when you give them, then delivers the tool calls; `usage` and `cost` are reported like a provider's. `finish_reason` is the mapped value and defaults to `"tool_calls"` or `"stop"`; `native_finish_reason` is the provider's own value where the route delivers it, and `service_tier` the tier the provider reports serving, which the call record keeps as `served_service_tier` (a stream reports it on its final frame). The fake sits after LiteLLM normalization and accepts these separately. `"length"` raises `OutputLimitError` in every lane, `"content_filter"` raises `ContentFilterError`, and a demonstrated native failure beside `"stop"` raises `ProviderFailureError`. Streams deliver their chunks before raising; tool streams yield no terminal result. `no_choice=True` rejects `native_finish_reason` and `service_tier`.

The installed fake is **process-wide**: it reaches the sync wrappers and threads your application starts itself, such as a web server under test, and concurrent tests in one process share it. Nested installs stack, and leaving a block restores the one before. With no fake installed, the real transport runs.

### Faking a decision call

A [decision call](#decision-calls) reaches a separate function passed as
`decide=`. It receives a frozen `DecisionRequest` and returns a
`DecisionReply`:

```python
from llmkit import PredicateAnswer, TokenUsage
from llmkit.testing import REFUSED, DecisionReply, DecisionRequest, install

def decide(request: DecisionRequest) -> DecisionReply:
    if request.feature == "refusal-test":
        return DecisionReply({"spam": REFUSED})
    return DecisionReply({"spam": PredicateAnswer(probability=0.97)}, usage=TokenUsage(120, 0, 120))

with install(decide=decide) as transport:   # or install(fake, decide=decide)
    run_the_app()
print(transport.decision_requests)            # every decision request the fake answered
```

A `DecisionRequest` carries `feature`, `label`, `call_id`, `attempt`, `input`,
`questions` (keyed by name), the routed `model` (`"gemini/gemini-decision-1"`
by default), `provider`, `timeout`, and `kind`, always `"decision"`. A
`DecisionReply` maps question names to a `PredicateAnswer`, `ChoiceAnswer`,
`ScoreAnswer` or `REFUSED`. A question the reply leaves out, or answers with the
wrong kind of answer, is refused too, as LiteLLM refuses it; a name the request
did not ask raises `ValueError`. `usage`, `cost` and `delay` work as on `Reply`,
and the failure helpers below can be raised from `decide=` as well. A
`decide=` function alone fakes only decision calls; a chat call made under it
raises `TypeError`, and so does a decision call made under a fake with no
`decide=`. The route check still runs, so configure `Provider.GOOGLE` with a
placeholder `GEMINI_API_KEY`.

### Simulating failures

The failure helpers build the exceptions providers really raise, so llmkit's retry, back-off, adaptive concurrency and circuit breaker treat them exactly like a real provider's, and so does your own `except LLM_RECOVERABLE_ERRORS`:

| Helper | Raises | Retried | Throttle signal |
|---|---|---|---|
| `rate_limit_error(retry_after=None)` | `openai.RateLimitError` (429, optional `Retry-After`) | yes, after `Retry-After` when given | yes |
| `service_unavailable_error(retry_after=None)` | `llmkit.exceptions.ServiceUnavailableError` (503) | yes | yes |
| `server_error()` | `openai.InternalServerError` (500) | yes | no |
| `timeout_error()` | `openai.APITimeoutError` | yes | no |

Raise one from the fake. `Reply(cost=...)` accepts `None` or a finite nonnegative non-bool number; invalid cost or delay values raise `ValueError` at construction. `Reply(..., delay=seconds)` requires a finite nonnegative number, excluding booleans, and answers late, and the wait is spent inside the rate-limiter slot, as a slow provider's would be. The call's [`timeout`](#per-request-timeout) applies to the fake as to a provider: a delay longer than it is cut off with a `TimeoutError` and retried like a stalled request, so a host's timeout handling can be tested offline. On a stream the delay comes before the first chunk. Fault scripts compose from the request: refuse the first N attempts of one feature with `request.attempt`, or keep refusing one feature until its retry budget is spent. Tell a readiness probe from real work by its `feature` or `label`.

### What the fake does not see

- **Cache hits and shared in-flight requests.** The [response cache](#response-cache) sits above the fake. A hit never reaches it, and an identical buffered request that joins one already in flight shares that one round trip. Configure no cache, or pass `cache=False`, when a test counts requests.
- **Calls with no configured provider.** The provider is resolved before the round trip, and a key-based provider raises without its key. Configure one that needs none, such as Ollama, or give the provider a placeholder key. A `Provider` member passed as `provider=` is built from the environment, so a key-based member needs its variable set under test (`monkeypatch.setenv("OPENAI_API_KEY", "placeholder")`); `provider=Provider.OLLAMA` needs nothing.
- **Mid-stream failures.** A fake can fail a streaming call before its first chunk, not partway through.

Patching llmkit's private modules (`llmkit._litellm` and its functions) is unsupported: those are internal test seams and change without notice. `llmkit.testing` is the supported way.

## Development

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run python scripts/typecheck.py          # recommended tier; clean with no baseline
uv run pytest
```

These four are offline checks CI runs on pushes to `main` and on pull requests; plain
`uv run pytest` needs no network and no credentials. A change to provider
behaviour (a structured-output mode pin, a default model, an adapter) also needs
the live provider suite, `uv run pytest tests/integration --run-live`, which
makes real calls and needs every provider's credentials. The full requirements
are in [`docs/work/definition-of-done.md`](docs/work/definition-of-done.md), and
the contribution workflow is in [CONTRIBUTING.md](CONTRIBUTING.md).

## Status & support

`llmkit` is a small, opinionated, **best-effort** project, extracted from a real
application and maintained in the open. It is used in production by its author
but carries no support SLA. Bug reports and focused pull requests are welcome —
see [CONTRIBUTING.md](CONTRIBUTING.md). For security issues, see
[SECURITY.md](SECURITY.md).

Releases follow [Semantic Versioning](https://semver.org/). While the version is
below 1.0, a minor release can carry breaking changes; every one is called out
under **Breaking** in [CHANGELOG.md](CHANGELOG.md), along with migration notes
for renamed or removed APIs. This README describes the code on `main`, so it can
run ahead of the latest release on PyPI — check the changelog's `[Unreleased]`
section for what has not shipped yet.

## License

MIT — see [LICENSE](LICENSE).
