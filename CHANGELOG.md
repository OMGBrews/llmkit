# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Each failed attempt says whether its call failed there.** A new nullable
  `retry` key records what the call's own retry loop decided after a failed
  attempt: `retrying` (decided before the backoff wait, so a `retrying`
  attempt with no later attempt is a call cut off while it waited), or a final
  value naming why the call stopped: `final:attempts_exhausted`,
  `final:validation_exhausted`, `final:not_retryable`,
  `final:output_streamed` (a stream had already yielded output) or
  `final:cancelled` (a cancellation, an interrupt or an abandoned stream). A
  cache hit rejected by `on_result` reads `retrying`. A call with
  `retry=NO_RETRY` and no loop of your own around it gets its value from the
  same rule. It is `null` on a successful attempt and on an attempt that failed
  with an ordinary error under a retry loop other than the call's own (your
  own `with_retries` or `with_retries_stream` loop, or that of an llmkit call
  whose `on_result` hook made this call), where a call failed only if its
  highest `attempt` ended in error. It is in the YAML body after `attempt`, appended to
  the `index.jsonl` line after `llmkit_version`, and, when not `null`, ends
  header line 2 as `retry=<value>`, so `grep -l 'retry=final' *.yaml` lists
  the attempt that ended each failed call (one cut off during a backoff wait
  ends on `retrying` instead). `format_version` stays `1`. The
  reader's guide seeded in new log folders leads with the key and keeps the
  highest-attempt rule and its recipe for files without it; folders that
  already hold a guide keep it.

- **Each structured repair round's outcome is in the record.** Every
  structured-output `requests` entry whose answer reached the schema check now
  carries `outcome`: `status: accepted`, or `status: rejected` with that
  round's own validation `errors` as `loc`, `msg` and `type` items. A rejected
  round no longer has to be read from the wording of the next entry's re-ask.
  `accepted` means the answer passed schema validation; a later `on_result`
  rejection shows in the record's `error`. No item copies the answer: pydantic's
  `input` and `ctx` are left out, though a value or key pydantic itself names
  in `msg` or `loc` (a union tag, a forbidden extra key) is kept. `outcome` is `null` on text, tool and compose
  entries, a send that failed, was filtered or truncated, the refused send of a
  temperature reissue, and a response with no choices; the YAML sink writes it
  as `null` on every entry that lacks it. The key is optional on
  `RequestSnapshot`, and the new `RequestOutcome` and `OutcomeErrorItem` types
  are exported from `llmkit` and `llmkit.logging`. `format_version` stays `1`,
  so a folder that already holds a reader's guide keeps its old text.

- **A decision call: closed questions answered with probabilities.**
  `decision_llm_call` and `decision_llm_call_sync` send one input and named
  closed questions to a decision model and return each answer's
  probabilities, not generated text. Questions use LiteLLM's vendor-neutral
  vocabulary: `PredicateQuestion` (yes/no), `ChoiceQuestion` and
  `ScoreQuestion`, with `ChoiceOption` and `ScoreLevel`. A `DecisionResult`
  holds `PredicateAnswer`, `ChoiceAnswer` or `ScoreAnswer` values keyed by
  question name, with token usage and LiteLLM's cost estimate; a predicate
  answer has no confidence, choice and score answers have one where the
  provider returns it. It is llmkit's first call that is not a chat
  completion: it goes through `litellm.adecisions`. It is served on Google
  AI Studio only (`GoogleProvider`, including a custom `base_url`), with
  `gemini-decision-1` as the default model; every other route raises
  `DecisionRouteUnsupportedError` before any request. When the provider
  refuses any question, the call raises `DecisionRefusedError`, naming the
  refused questions and carrying the other answers, usage and cost; it is
  not retried by default. The call is logged, retried on transient errors and
  rate limited like the chat calls, sharing the Google AI Studio route's
  budget, adaptive limit and circuit breaker. It honours only `model`,
  `provider`, `retry` and `timeout` from `LLMCallOptions`; a bundle that sets
  a chat-only field raises `ValueError`. It never reads the response cache.
  `llmkit.testing` fakes it through `install(..., decide=...)`, with
  `DecisionRequest`, `DecisionReply` and `REFUSED`. Each attempt's record has
  `schema: decision`, the input as `prompt` and the answers keyed by name as
  `response`. A new nullable `questions` key, last in the YAML body and not
  on the `index.jsonl` line, holds the questions asked; `format_version`
  stays `1`. Measured live on 2026-12-15 at LiteLLM 1.113.5 against Google
  AI Studio.

- **The log folder says when records were lost before reaching it.** When
  the built-in `LocalYamlLogSink` is installed, records lost before any write
  (a full delivery queue, delivery closed or unavailable, a stopped worker, an
  exit drain that timed out, a failed record preparation) are counted by
  reason and written to `index.jsonl` with the installation's next successful
  write: one marker line per reason, with `dropped`, `reason`, `timestamp`,
  `process_id`, `format_version` and `llmkit_version`, and no `file` key and
  no record content. Markers are a lower bound; the README lists the losses
  no later write can carry. The format contract now says index lines come in
  kinds and a line without `file` is not an attempt; `format_version` stays
  `1`. A folder with no losses is unchanged, and `transform` skips still leave
  no trace. The reader's guide seeded in new log folders describes the marker
  and filters its failed-calls recipe to lines with `file`; folders that
  already hold a guide keep it.
- **An opt-in limit for inline images and files in the log.**
  `LocalYamlLogSink(max_inline_blob_bytes=n)` writes
  `data:<media type>;llmkit-elided,bytes=<decoded length>,sha256=<hex>` in
  place of every string that is wholly a base64 `data:` URL decoding to more
  than `n` bytes, in `prompt`, `response`, `tool_calls` and each
  `requests[].messages`. A 1 MB image no longer makes a 2.7 MB record. It is
  off by default (`None`), runs after `transform`, never changes the record
  `capture_llm_records()` returns, and rejects `0`, negatives and non-integers
  with `ValueError`. Malformed and non-base64 `data:` URLs, raw base64 and
  `data:` URLs inside longer strings are written unchanged. The reader's guide
  seeded in new log folders describes the marker; folders that already hold a
  guide keep it.
- **Request history shows more of what llmkit prepares for LiteLLM.**
  `requests[].settings` now records `parallel_tool_calls`, translated
  `service_tier` or `speed`, and the nested fields
  `extra_body.provider.require_parameters`, `extra_body.reasoning.effort`
  and `stream_options.include_usage` when present. Other fields under
  `extra_body` and `stream_options` stay out of the record.
- **Records say whether a fake answered.** `LLMCallRecord.transport` is
  `"fake"` when an `llmkit.testing` fake was installed when the record was
  built and `"provider"` otherwise, on every lane, cache hits included
  (`None` only on a directly constructed record). Records a test run writes
  no longer read as real provider calls. The default sink writes it in the
  YAML body after `provider` and on the `index.jsonl` line just before
  `format_version`.
- **The mapped finish reason is recorded.** `LLMCallRecord.finish_reason`
  carries LiteLLM's normalized reason (`stop`, `length`, `tool_calls`,
  `content_filter`, ...) on every lane wherever the transport delivered one:
  clean, truncated, filtered, provider-failed and validation-failed attempts.
  It is `None` for a response with no choices, an attempt that failed before a
  response, an abandoned stream and a cache hit, so a degenerate no-choice
  answer or an unexpected reason no longer reads as a plain clean `ok`. The
  YAML body carries it just before `native_finish_reason`; `index.jsonl` does
  not. `StructuredOutputError.finish_reason` carries the rejected
  completion's mapped reason on the structured lane.
- **The log record format is versioned, and every record says so.** The
  default sink's YAML body and `index.jsonl` keys are now a documented
  contract that only grows (see the README's "The record format is a versioned
  contract"). Every YAML body opens with, and every index line carries,
  `format_version` (an integer, `1`, exported as
  `llmkit.logging.RECORD_FORMAT_VERSION`; it changes only when a key is
  removed, renamed or retyped, the index keys are reordered, or header line 1
  changes shape) and `llmkit_version` (the installed `omg-llmkit` version).
  New index keys are appended at the end of the line; a parser that pins the
  index line's key set sees the new keys there.
- **More of the record is searchable without opening it.** `error_type` (the
  exception class at the start of `error`) is in the YAML body and on the index
  line; `prompt_tokens`, `completion_tokens` and `total_tokens` are copied flat
  onto the index line; and `process_id` (`<pid>-<random>`) names the writing
  process in both. Multi-line text is written as YAML literal blocks and long
  lines are no longer folded, so a phrase from a prompt is findable with
  `grep`; the values `yaml.safe_load` returns are unchanged.

- **A repaired answer is visible without opening the record.** `repairs`, in
  the YAML body after `attempt`, on the index line and, when not zero, as a
  `repairs=<n>` suffix on header line 2, counts the requests in an attempt
  that re-asked the model about an answer it rejected. A structured call whose
  first answer failed validation and whose repair succeeded used to read
  `# ok` with nothing near the top to say so; `grep -l 'repairs=' *.yaml` now
  lists every such attempt. A refused-temperature reissue is not counted.
- **A reader's guide in every log folder.** The default sink writes a short
  `README.md` into each folder it writes records to, after the first
  successful write there, so an agent opening the folder cold learns that a
  file is one attempt, the header's shape, where rejected answers are, and a
  few `grep`/`jq` recipes. Its first line is a marker naming the record format;
  the sink replaces the file only when that marker names an older format, and
  never touches a `README.md` without it. It is created `0o600` on POSIX and
  is never pruned.
- **Provider cache token counts in usage.** `TokenUsage` and
  `LLMCallRecord.usage` now carry `cache_write_tokens` and `cached_read_tokens`
  through structured, buffered text/tool and streamed text/tool calls and their
  usage-bearing failures. The YAML log retains them; `index.jsonl` remains
  compact and omits usage. Both fields default to `None` when absent from
  LiteLLM's normalized usage; upstream synthesized zeros remain zero. Existing
  token totals and rate-limit accounting are unchanged. The counts are
  aggregates, without retention-duration splits, and do not promise enough
  information for exact billing.

### Changed

- **The LiteLLM minimum is now `1.108.16`.** It is the first LiteLLM release
  that ships `GeminiDecisionsConfig`, which the decision call needs on Google
  AI Studio; 1.108.15 and earlier lack it. The pydantic floor is unchanged:
  1.108.16 allows the same pydantic versions. The MCP-handler bypass for
  LiteLLM 1.108.0 to 1.108.3 stays in place for now, although the new floor
  no longer admits those releases.
- **Stream cancellation has a distinct error.** A cancellation delivered
  into a text or tool stream or a cached replay now records `CancelledError`
  with any message. Closing an incomplete stream between items still records
  `STREAM_ABANDONED_ERROR`. Both paths submit the record without waiting.
- **Streams keep their starting run.** Each attempt or cache replay now
  resolves `run_id` at its start and retains it through completion or close,
  even when it was `None`. Later changes to scope, process default or
  `LLMKIT_RUN_ID` apply to subsequent lookups.

- **Small log indexes now rotate daily** when age retention is enabled.
  Housekeeping rotates the whole index once a call start reaches 24 hours,
  so old entries and provider error excerpts can eventually age out even
  below the size limit. Read timestamped generations as well as `index.jsonl`,
  which can be absent after rotation. `max_index_bytes=None` now disables
  only size rotation. Set `retention_days=None` to disable age rotation
  and deletion, or both to `None` to skip housekeeping.
- **The index line's `error` is bounded.** An `error` longer than 500
  characters (`INDEX_ERROR_MAX_CHARS`) is cut on the `index.jsonl` line and
  ends with `[truncated; the full error is in the YAML file]`. The YAML body
  keeps the whole text. A provider message can embed a traceback; an unbounded
  line could exceed the size POSIX appends write whole.

### Fixed

- **A `run_sync` timeout says what timed out.** When a direct `run_sync` wait
  expired, the `TimeoutError` had no message, so a caller logging `str(exc)`
  recorded an empty string. It now reads, for example, `llmkit run_sync: no
  result from fetch after 600s; the coroutine is being cancelled`, or on the
  loop-on-loop fallback, where the coroutine cannot be cancelled, says the wait
  was abandoned and the coroutine is still running. The error is still a
  `TimeoutError`, chained to the original, and a `TimeoutError` raised by the
  coroutine itself passes through unchanged. The sync call wrappers pass
  `timeout=None` and never reach this limit.

- **Paid failed attempts record what they cost.** A completion the provider
  truncated (`OutputLimitError`), filtered (`ContentFilterError`) or marked
  failed (`ProviderFailureError`) was still answered and billed, but its record
  wrote `approximate_cost: null` and a `$?` header on most lanes, so a sum over
  a log folder left out exactly the attempts that ran away. Every lane now
  records the reported cost in the YAML, header line 1 and `index.jsonl`.
  `FinishReasonError` and `OutputLimitError` gain an `approximate_cost`
  attribute. `$?` now means no completion arrived, the model is unpriced, or a
  stream reported no usage; the reader's guide in new log folders says so,
  and folders that already hold a guide keep it.
- **A structured attempt's cost covers its repair sends.** After instructor's
  in-call schema repair, `approximate_cost` on the record and on
  `StructuredOutputError` was the last send's cost while `usage` was the
  in-call total; it is now the sum of every send that returned, and the new
  `approximate_cost` on `FinishReasonError` and `OutputLimitError` is that
  sum too. When the last send reported a cost but no token counts, the
  attempt's `usage` and TPM debit now still cover the earlier sends. A repair that ends in a content filter or provider failure now
  records and debits to the TPM limit the in-call total `usage` rather than
  the last send's. A truncation after a repair now reports the truncated
  send's own counts in `output_limit`, `OutputLimitError.completion_tokens`,
  its `diagnostics` and its message (it used to report the in-call total, so
  a reply under `max_tokens=5` could read "generated 10 tokens"), while its
  `usage` stays the total. A structured truncation's `diagnostics` and
  `output_limit` now write `reasoning_tokens: null` when the provider reported
  no breakdown, where instructor's tally wrote `0`.
- **A structured truncation is debited to the TPM limit.** It was the one
  ending of a structured attempt that debited nothing.
- **A truncation with no reported count no longer says "generated None
  tokens".** The `OutputLimitError` message reads "generated token count not
  reported" instead.

- Text and tool streams retain their own `queue_wait_ms` even when the
  consumer makes another call between chunks.
- A completed tool stream's `duration_ms` stops when the final result is
  assembled, excluding time the consumer spends running tools afterward.

- **A child forked right after import no longer crashes or hangs with LiteLLM
  1.113.** LiteLLM 1.113 fetches its model cost map on a background thread
  during import, and starts that fetch again in any child forked before it
  finished. On macOS such a child was killed by a signal or hung, and on Linux
  its exit could stall. llmkit now hides the unfinished fetch from the child:
  the child starts none, keeps the cost map the parent had at the fork (the one
  bundled with LiteLLM) and prices `approximate_cost` from it. The parent's
  fetch is unaffected.

- **Structured calls retain their validation contract with Instructor 1.18.**
  Request schema preparation remains independent of strict local JSON parsing,
  so open objects and mapping schemas are preserved without allowing type
  coercion in answers. Empty-choice responses stop in-call repairs and retain
  usage from earlier repair attempts before the outer validation budget applies.

- **Default Gemini 3 requests no longer acquire a sampling temperature.**
  The LiteLLM minimum is now `1.108.0`, which removes the injected
  `temperature: 1.0` when callers omit it. Both Google AI Studio and Vertex AI
  preserve absent sampling fields through request-body transformation. llmkit
  retains its MCP-handler bypass so tool calls work without installing `mcp`
  on the new floor too.

- **A forked child writes its own logs.** A process forked after llmkit had
  logged a call, with `os.fork()` or a `multiprocessing` fork-context worker,
  inherited the parent's delivery state without its worker thread: its records
  never reached the sink and `flush_llm_logs()` returned `False`. A child
  forked while another parent thread was submitting a record could also hang
  on a lock that thread held. A forked child now gets its own delivery worker,
  unheld logging locks and fresh `get_logging_health()` counts; the parent's
  queued records stay with the parent. A `multiprocessing` worker should call
  `flush_llm_logs()` before it returns, because llmkit's exit drain does not
  run there.

- **The sync API works in a forked child.** A process forked after the parent
  had made a `*_sync` call inherited the parent's sync loop without the thread
  that runs it: the child's `*_sync` calls never returned, and its normal exit
  waited ten seconds on that loop. A child forked while a parent thread held
  one of llmkit's rate-limiter, cache or transport locks could also hang on
  it. A forked child now starts its own sync loop on its first sync call, with
  fresh rate-limiter state under the parent's settings, unheld shared llmkit
  locks (including the configured `InMemoryLLMCache`'s) and LiteLLM's logging worker
  detached from the parent's loop, so the callbacks the parent had queued run
  only in the parent, including after a bare `run_sync` LiteLLM call. A sync
  stream opened before the fork raises in the child instead of hanging.

- **A refused tool call no longer shifts a retried call's attempt numbers.**
  Inside `with_retries`, a `tool_llm_call` or `tool_llm_call_stream` refused
  before any request (an unsupported `tool_choice`, an unsupported
  `output_schema`, a provider or model that cannot compose, or a registered
  config that would not build) still claimed its `feature` and `label`. A
  later call with the same `feature` and `label` then recorded its attempts
  under two call ids, the second starting at attempt 2. These refusals now
  raise before the claim, as the service-tier refusal and the other lanes'
  refusals already did. The errors and their messages are unchanged.

- **A failed structured answer records what it cost.** A structured answer
  that fails validation now writes the provider-reported `usage` (on the
  structured lane, instructor's total across its in-call repairs) and
  `approximate_cost`, which used to be `null`, and debits those tokens to the
  TPM limit, including when the repair re-ask then fails on transport (the
  record then names the transport error). `StructuredOutputError` gains
  `usage` and `approximate_cost`, filled on the structured and compose lanes;
  on the structured lane both are totals over the attempt's repair sends (see
  "A structured attempt's cost covers its repair sends" above).

- **A rejected answer stays in the record.** A validation-failure record now
  keeps the rejected answer in `partial_text`: the answer text on the
  structured and compose lanes, and a rejected tool round's raw arguments,
  verbatim and joined with a newline between calls, on both tool lanes. Before, it reached the
  record only when a later repair happened to carry it in `requests`.

- **An interrupted stream is no longer recorded as clean.** A
  `KeyboardInterrupt` or `SystemExit` raised inside a `text_llm_call_stream`
  attempt or cache-hit replay, or a `tool_llm_call_stream` attempt, was
  recorded `# ok` with `error: null`. It is now recorded as `KeyboardInterrupt`
  (or `"<Type>: <message>"`) and raised.

- **An interrupt on the sync loop no longer breaks later sync calls.** A
  `KeyboardInterrupt` or `SystemExit` raised inside a `*_sync` call or a step
  of a sync stream, for example by a hook or tool calling `sys.exit()`, ended the
  `llmkit-sync-loop` thread. The caller received the interrupt, but every
  later sync call in the process then raised `RuntimeError: Event loop is
  closed` or waited forever, and exit printed the same error. The interrupt
  still reaches the caller, and the loop now keeps running on the same thread.

- **A lone surrogate no longer loses a record.** A lone surrogate (for
  example from a `surrogateescape` file name in an exception message) in a
  record's `error` lost its `index.jsonl` line, and one in `feature` or
  `label` lost the whole record. The index line now escapes it as `\udXXX`,
  file names replace it with `_`, and the header escapes it.

- **The first-write notice names the directory as the sink uses it.** It
  printed the symlink-resolved path, which could differ from
  `default_log_dir()` and `LLMKIT_LOG_DIR`; it now prints the absolute path
  the sink froze, symlinks intact.

- **A whitespace-only `LLMKIT_LOG_DIR` counts as unset.** It used to name a
  directory called `"   "` under the current directory.

- **Numeric settings reject invalid values before they disable bounds or harm
  the shared sync loop.** Caller timeouts, token caps and temperatures are
  validated during option resolution, including cache hits. Provider-supplied
  numeric timeouts are checked at send time. Sync waits, cache capacity, YAML
  retention bounds and fake reply delays and costs are checked at entry.

  **Compatibility:** NaN, infinities, booleans and non-numbers now raise
  `ValueError`; negative timeouts, waits, reply delays and costs do too.
  Token caps, cache capacity and retention bounds require positive integers,
  rejecting floats and zero. Temperature has no range restriction. Sync waits
  above `threading.TIMEOUT_MAX` raise; use `None` for an unlimited wait.
  Supply `httpx.Timeout` through a provider subclass's `completion_kwargs()`,
  rather than a call keyword or options bundle. Shared duration validation
  also changes incidental `TypeError` for non-numbers in cache configuration,
  `LogDeliveryPolicy` and `flush_llm_logs` to `ValueError`.

- **Provider finish reasons are preserved and classified before success.**
  Native reasons that LiteLLM delivers now reach call records as
  `native_finish_reason` (YAML body only), and tool results as
  `native_stop_reason`. Every lane raises `ContentFilterError` on
  `content_filter`, `ProviderFailureError` on a demonstrated native failure
  mapped to `stop`, and `OutputLimitError` on `length`, before parsing tool
  arguments. Filters and failures spend no structured schema-repair request;
  provider failures use the transient retry allowance, while filters and
  truncations fail fast by default. These answers are never cached. Streams
  deliver their text before raising and are never replayed after a delta.
  Missing and unknown reasons remain complete without message-text guessing.
  Synthetic transform measurements at LiteLLM 1.104.0 and 1.106.6 show native
  preservation on buffered OpenAI-compatible and Google routes; every stream
  and buffered Anthropic, Bedrock and Ollama lose the native before llmkit.
  The README records the per-route coverage; this is not live evidence.

  **Compatibility:** tool turns that previously returned
  `stop_reason="length"` now raise `OutputLimitError`, including turns with
  well-formed tool calls. `content_filter` now raises `ContentFilterError`
  instead of returning or parsing filtered text. Custom `retry_on` tuples
  must name `ProviderFailureError` to retry native failures; the default
  policy already includes it. An explicit `retry_on` naming
  `ContentFilterError` opts into filter retries.

- **A stalled cache store no longer holds a call.** `configure_llm_cache`
  takes a keyword-only `timeout`, the seconds one store `get` or `set` may
  take, 1.0 by default. llmkit cancels an operation that overruns it: a read
  becomes a miss and the call goes to the provider; a write is dropped and the
  call returns its answer unchanged. Either is warned once on the
  `llmkit.cache` logger, like any other store failure, as a `TimeoutError`
  naming the operation and the budget. Previously a store whose `get` or `set`
  never returned held the call indefinitely, before the provider request or
  after the answer had arrived, whatever the call's own `timeout`. `None`
  turns the bound off; omitting `timeout` on a later call keeps the configured
  value; NaN, infinities, negative numbers and booleans raise `ValueError`.
  The bound is cooperative: a store that blocks the event loop synchronously
  or swallows cancellation is outside it. A store slower than one second that
  used to answer now misses or drops its write: raise `timeout` for it. The
  cache-failure warning now says a failed write returns the answer and stores
  nothing, where it said every failure proceeded as a miss. A buffered call
  that joined an identical call in flight still waits for that call's
  provider pass to answer, fail or be cancelled, bounded by the leading
  call's `timeout` and retry budget; that is now documented rather than left
  implied.

- **A raising logging handler no longer replaces a call's outcome.** When a
  host's `logging.Handler` raised while llmkit reported a problem it had
  already contained, the handler's exception surfaced in place of the result
  or of the provider's error: a broken cache `get` raised with no provider
  request, a raising sink failed the call on the direct write path, a retry
  warning stopped a call that would have succeeded on attempt 2, an exhausted
  retry raised the handler's error instead of the provider's, and a raising
  backpressure callback escaped admission. Cache, log sink, retry,
  backpressure and other call-path diagnostics now go through one shared
  seam that contains ordinary exceptions and counts each loss in the new
  `get_diagnostics_health()`. Managed log delivery stays available after a
  raising handler; previously the `llmkit-log-delivery` worker stopped and
  every later record was dropped as `unavailable` for the life of the
  process. Records still name their real call site in `funcName` and
  `lineno`, and an explicit `exc_info` is forwarded unchanged.
  `asyncio.CancelledError`, `KeyboardInterrupt` and `SystemExit` raised by a
  handler still propagate, and on the delivery worker still take its
  existing fatal path. A handler that blocks is not contained: diagnostics
  run inline on the calling thread or the delivery worker. Configure-time
  logging, such as the rate limiter's "Configured LLM rate limit" notice, is
  not routed.

- **Streamed tool rounds re-ask malformed calls before anything is yielded.**
  `tool_llm_call_stream` and its sync form now give a round whose every
  requested call is malformed the buffered lane's validation allowance when the
  round streamed no prose: the retry carries the rejected calls and their
  errors, within `validation_max_attempts` and the overall `max_attempts`
  ceiling, and its log record and testing fake request show the repair history
  (`repair=True`) under the same `call_id`. A round that streamed any prose
  first still raises unretried, whatever the policy lists, because those deltas
  already reached the caller. Partly malformed rounds are unchanged. llmkit
  executes no tool in either case.
  **Compatibility:** a tool-only streamed round whose every call is malformed
  now makes up to two paid requests by default instead of one. A host that
  caught the first-attempt `ToolArgumentError` to read `round_errors` now sees
  attempt 2's rejections; attempt 1's are only in its log record. The opt-outs
  are `validation_max_attempts=1`, `max_attempts=1` or `NO_RETRY`: a custom
  `validation_retry_on` that omits `ToolArgumentError` no longer prevents the
  re-ask, matching the buffered lane. Such a round inside an outer llmkit
  retry loop now runs a single pass and emits the double-wrap `RuntimeWarning`
  the buffered lane already emits.

- **Reliability budgets reject values that defeat their bounds.**
  `RetryPolicy` now requires `max_attempts` and `validation_max_attempts` to be
  positive integers (not bools or floats), and `backoff_base_seconds`,
  `max_backoff_seconds` and `retry_after_cap` to be finite and not bools. NaN
  used to slip past every comparison, so it skipped the computed backoff or
  disabled a cap, and a fractional count ran a different number of passes on
  the buffered and streaming loops. `RateLimitPolicy` applies the same
  rule to `max_concurrent`, `rpm` and `tpm`, and rejects a bool
  `breaker_cooldown`, in its constructor. A `Retry-After` value
  that parses to NaN or infinity, from the attribute or either header, is
  now treated as unparseable, so the next source is read and otherwise the
  computed exponential runs, where `Retry-After: inf` used to sleep the full
  cap (or forever with an infinite cap). The exponential ceiling no longer
  raises `OverflowError` from retry 1025 under a large `max_attempts`; it
  sleeps `max_backoff_seconds`.
  **Compatibility:** values previously accepted now raise `ValueError`: NaN,
  infinity and bools for any of these settings, fractional or float attempt
  counts such as `3.0`, and float `max_concurrent`, `rpm` or `tpm` values
  such as `rpm=3.5e3`. A host building these from configuration should
  convert the value to an `int` (or a finite float) at its source.

- **Snapshot call inputs at first execution.** Messages, nested content and
  assistant tool-call history, plus offered tools and their parameter schemas,
  now have one private baseline for request preparation, retries, cache identity
  and logging. Async coroutines capture on execution; async and sync streams
  capture on first advancement. Caller mutations after that boundary cannot
  change an active call, and captured records cannot mutate future retries.
  Copying leaves caller data untouched but requires it to stay stable while
  copying; provider instances, model classes and callbacks remain shared.
  **Compatibility:** nested data must use exact built-in dictionaries, lists
  and tuples with string keys and plain scalar leaves. Custom containers,
  subclasses, opaque objects and cycles now raise a path-bearing `TypeError`
  before cache or transport activity, without invoking custom copy hooks.
  General outer sequences remain supported. `LLM_CACHE_KEY_VERSION` is now 5
  to retire entries that could have paired a pre-mutation key with an answer
  to changed inputs.

- **Consistent original inputs and prepared-request logs.** Every call record's
  `prompt` now means the original snapshot. **Compatibility:** tool repair
  history, buffered and streamed, moves out of `prompt` and into the new
  `requests` list.
  Its detached `RequestSnapshot` dictionaries contain prepared messages, wire
  tools, a repair flag and allowlisted settings for every llmkit-controlled
  dispatch, including Instructor repairs and temperature reissues. Entries
  survive failed, cancelled and abandoned dispatches; cache hits and attempts
  stopped before dispatch have empty histories. The history describes attempted
  dispatches to LiteLLM, not unobserved SDK retries or final HTTP payloads.
  YAML includes it; the compact index remains unchanged. Call return types
  and record-per-attempt organization are unchanged.

- **Declare the supported OpenAI SDK major.** Require `openai>=2.20.0,<3`.
  SDK 3 uses `httpx2`, while llmkit's transport classification, retry-header
  handling and testing helpers currently use `httpx`. Fresh installs now stay
  within the supported major instead of admitting incompatible error objects.

- **Normalize uncovered transient provider errors.** At llmkit's buffered and
  streaming provider boundaries, API errors with mapped status 500, 502 or 529
  that were outside the transport set now become public `TransientProviderError`
  instances. They retry within the existing attempt ceiling and are catchable
  through `LLM_RECOVERABLE_ERRORS`; streams still never replay after yielding
  an item. The original cause, available mapped status, provider/model, response
  and numeric `retry_after` are retained. Already recognized errors keep their
  types, including the existing native-503 `ServiceUnavailableError` behavior;
  permanent errors and other uncovered statuses remain excluded.
  **Compatibility:** custom `retry_on` tuples naming only the original
  `BadGatewayError` or provider `APIError` class must include
  `TransientProviderError` for these newly normalized cases. Matching does not
  follow the original cause. Independent raw LiteLLM calls inside `with_retries`
  are not normalized. Coverage uses synthetic native-error mapping fixtures;
  it does not establish that live providers emitted these failures or recover
  metadata discarded by LiteLLM.

- **Bounded managed log delivery.** Calls use one daemon sink worker, a queue
  defaulting to 256 waiting records, and at most 100 ms of delivery waiting.
  Cancellation and stream abandonment do not wait for the sink. Record capture
  happens before admission; paths are captured only when completion is observed
  within the wait and never appended later. Queued ordinary containers receive
  private snapshots; opaque objects keep shared-reference semantics. New
  `LogDeliveryPolicy`, `flush_llm_logs` and `flush_llm_logs_async` configure and
  inspect bounded draining (one second by default). Health reports queue state,
  dropped delivery and expired waits separately. Process exit performs one final
  bounded drain; explicit low-level writes remain synchronous.


- Buffered tool calls now attach the latest rejected tool-call turn and one
  validation-error result per call when re-asking an all-malformed round,
  followed by a user instruction to issue a corrected tool call.
  Invalid or non-object JSON is safely replayed as `{}` with the raw arguments
  in the error result; missing ids or names retain the original blind re-ask.
  Strict argument validation and retry budgets are unchanged. Streamed tool
  calls re-ask the same way before anything is yielded (see the entry above).
  Whole-round `ToolArgumentError` exposes
  all rejections in `round_errors`; individual salvaged errors leave it empty.
  Repair-attempt logs include the added history in `requests`; both logs and
  testing fakes keep the original `prompt`. Fakes expose prepared `messages`
  and mark `repair=True`.

### Added

- **The default log folder falls back instead of losing every record.** When
  nobody chose a log directory and the project's `data/llm-logs/` cannot hold
  files (a file named `data` or `data/llm-logs`, a read-only project, a
  broken or looping symlink), the default `LocalYamlLogSink` now writes to the
  per-user state directory and logs one WARNING naming both folders and
  `LLMKIT_LOG_DIR`. Before, every write failed. A deleted current directory
  falls back too: `default_log_dir()` returns the per-user directory instead
  of raising `FileNotFoundError`, and the WARNING says the current directory
  is unavailable. Only errors meaning the location can never hold the
  process's files trigger the move, and only before the sink's first
  successful write; a full disk still fails visibly, as do an unusable
  `LLMKIT_LOG_DIR` and an explicit `log_dir=`. No `.gitignore` is seeded in
  the per-user directory. `get_logging_health()` counts the move once as
  `degraded`, with the new `FailureStage` value `location` in `last_failure`.
  See [Where the logs go](README.md#where-the-logs-go).

- **Redact or skip records before they are written.**
  `LocalYamlLogSink(transform=...)` takes a synchronous function that
  returns the record to write, typically built with `dataclasses.replace`,
  or `None` to skip it. It runs on every write through the sink, and the
  file, header and index line use the record it returns, while
  `capture_llm_records()` keeps returning the original. Unlike a wrapping
  sink, a transforming sink keeps the built-in health counts and path
  capture. `LoggingHealth` gains `skipped`, which counts records the hook
  skipped. A hook that raises, or returns anything else, writes nothing and
  counts as `failed` at the new `transform` stage. Its warning names the
  exception type and where it was raised, never the message or traceback,
  and `last_failure.error` holds the type name alone. A non-callable or
  `async` transform is rejected with `TypeError`.

- **Logging can be switched off, and its retention changed, from the
  environment.** `LLMKIT_LOG=off` (or `0`, `false`, `no`; trimmed, any case)
  turns the import-time default sink off as `configure_llm_logging(None)`
  does; `on`, `1`, `true` or `yes` leave it on. It is read once, at the first
  logged call or the first `get_log_sink()` or `get_logging_health()`, never
  at import, and any `configure_llm_logging(...)` call wins over it. An
  unrecognised value fails closed: logging is off and one WARNING names the
  value. `LLMKIT_LOG_RETENTION_DAYS` sets the age bound of every
  `LocalYamlLogSink` built without `retention_days`: a whole number of days
  `>= 1`, or `forever`; it is read at the sink's first write, and an explicit
  `retention_days=`, `None` included, wins. An invalid value turns age
  pruning off for that sink, warns once per process and counts one degraded
  `housekeeping` outcome in `get_logging_health()`; it never fails a call. An
  empty or whitespace-only value leaves either variable unset, and a value a
  `.env` file supplies counts once LiteLLM has loaded it, which happens at the
  first call. The names are exported as `llmkit.logging.LOG_ENV_VAR` and
  `llmkit.logging.LOG_RETENTION_ENV_VAR`. The first-write INFO notice now
  names `LLMKIT_LOG=off` for the default sink (a sink set up in code says the
  variable does not disable it) and says where the retention came from.

  **Compatibility:** a process that already has `LLMKIT_LOG` or
  `LLMKIT_LOG_RETENTION_DAYS` set, for any reason, now honours it.
  `LocalYamlLogSink.retention_days` is now a property: assigning it is
  validated like the constructor argument, so assigning `0`, a negative, a
  float or a bool raises `ValueError` where it used to be accepted silently.
  Its default in the signature is a private sentinel rather than `30`
  (`DEFAULT_RETENTION_DAYS` still applies when the variable is unset).

- **The first dropped log record logs a WARNING.** The first record an
  installation drops (a full delivery queue, delivery closed or unavailable,
  the worker stopping, or the exit drain timing out) logs one WARNING on
  `llmkit.logging` naming `get_logging_health()`. It carries no payload or
  exception text. Later drops are only counted, as before, and
  `configure_llm_logging` re-arms the warning. Previously a drop was visible
  only in `get_logging_health()`.

  **Compatibility:** a new WARNING can appear under load or at exit. As for
  every contained diagnostic, a host handler that raises an ordinary
  exception on it is contained and counted; one that raises
  `KeyboardInterrupt` or a cancellation on a caller's path reaches the
  caller.

- **Moonshot and Alibaba are first-class providers.** `Provider.MOONSHOT`
  (`MoonshotProvider`) calls Moonshot's Kimi models through LiteLLM's native
  `moonshot/` route, defaulting to `kimi-k3.1-pro`; its key comes from
  `MOONSHOT_API_KEY` and its endpoint from `base_url`, else
  `MOONSHOT_API_BASE`, else `https://api.moonshot.ai/v1`. `Provider.ALIBABA`
  (`AlibabaProvider`) calls the Qwen models on QwenCloud through LiteLLM's
  native `qwencloud/` route, defaulting to `qwen3.7-plus`; its key comes from
  `QWENCLOUD_API_KEY` and its endpoint from `base_url`, else
  `QWENCLOUD_API_BASE`, else QwenCloud's Singapore pay-as-you-go endpoint,
  `https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1`.
  QwenCloud keys are regional, so an account elsewhere sets its own region's
  endpoint. Both accept only `api_key` and `base_url`, always send their
  endpoint as `api_base`, and translate the portable `"disable"` and
  `"lowest"` to `"none"`, which turns thinking off; both default models
  reason otherwise. On Moonshot that applies to models LiteLLM marks as
  reasoning: a listed non-reasoning model (`moonshot-v1`) is sent nothing, and
  an unlisted model raises `ReasoningEffortUnsupportedError`, because LiteLLM
  refuses the parameter on both. The default is unlisted in the maps bundled
  with LiteLLM 1.104.0 and 1.106.6, so there, without LiteLLM's remote map,
  the portable values raise on it. Alibaba pins structured output to
  `instructor.Mode.JSON_SCHEMA` without the strict upgrade; Moonshot pins
  `instructor.Mode.JSON`, because with thinking on `kimi-k2.6` ignored a
  `json_schema` response format, while `Mode.JSON` validated on the first
  attempt on `kimi-k2.6`, `kimi-k3` and `kimi-k3.1-pro`. Both are measured live on 2026-11-14 at LiteLLM 1.104.0,
  1.106.6 and 1.109.1: structured output validates with thinking on and off, and both
  streams report usage and a cost estimate. Limits measured on the same runs:
  Moonshot answers a named `tool_choice` with a 400 while thinking is on, so a
  call that names its tool needs `reasoning_effort="disable"`, and LiteLLM
  turns its `"required"` into an appended user message rather than enforcing
  it; Moonshot accepts a literal `"disable"` but keeps thinking, and QwenCloud
  rejects a literal `"disable"` and `"max"` with a 400, which is why both are
  translated. With thinking on, an Alibaba tool stream sent no prose before
  its call. Tools plus a response schema were not measured on either, so
  `output_schema=` on a tool call raises `ComposeUnsupportedError` there.
- **Call records carry the requested and the served service tier.**
  `LLMCallRecord` gains `requested_service_tier` and `served_service_tier`,
  both `str | None` and defaulted, written in the YAML body and on the
  `index.jsonl` line. The requested tier is the call's `service_tier` setting
  as the host wrote it (see the next entry), recorded on every attempt that
  reached the transport, failed ones included; the provider may translate it
  on the wire, as Anthropic does. The served tier is what the response, or the last stream frame
  that reported one, said was served: its `service_tier`, its usage block's
  `service_tier`, or Google's `trafficType`, verbatim, on failed attempts
  that received a response too. From LiteLLM 1.112.0, LiteLLM itself maps a
  Vertex traffic type to `default`, `priority` or `flex`. `null` means no tier reached llmkit, not that the
  requested tier was served. A cache hit records the requested tier and a
  null served tier. The requested tier is the one request setting the index
  carries, as the served tier's comparison key. `Reply`, `Reply.text` and
  `Reply.json` accept `service_tier` so a test can fake a served tier;
  `Reply(no_choice=True)` rejects it. Synthetic measurements through
  LiteLLM's OpenAI handler at 1.109.1 and 1.104.0 deliver the tier on
  buffered responses and on streams whose frames carry it, and not when only
  the final usage frame reports it; the README records the coverage. This is
  not live evidence. When llmkit sent Anthropic fast mode, the served tier is
  the `speed` the response's usage block reports (`fast` or `standard`),
  which never equals the requested `priority`.

- **A `service_tier` request setting.** A host can now ask for a provider
  service tier without subclassing a provider: a per-call `service_tier`
  keyword on every call function and its sync form, an
  `LLMCallOptions.service_tier` field, and a client-wide default on
  `LLMClientConfig.service_tier` and `make_provider(..., service_tier=...)`,
  resolved in that order. An explicit `None` on the call or the options asks
  for no tier and cancels a configured default, unlike `reasoning_effort`. A
  `Provider` member passed per call is built from the environment and carries
  no configured tier. Values must be a non-empty string or `None`; anything
  else raises `ValueError`. The new `ServiceTier` type names the portable
  values `"default"`, `"flex"` and `"priority"`; any other string is the
  provider's own tier name. Each provider forwards, translates or refuses
  the value through a new concrete `BaseProvider.service_tier_kwargs(tier,
  model)` hook, which a host-written provider may override (it is not part
  of `LLMProviderInterface`). OpenAI, OpenRouter, DeepSeek, Moonshot and
  Alibaba forward any value; Anthropic sends `"default"` as `standard_only`,
  `"priority"` as fast mode (`speed: "fast"`) on the models LiteLLM's model
  table marks `supports_speed`, and forwards its own `"auto"` and
  `"standard_only"` (refused, naming the upgrade, under a LiteLLM that does
  not send a tier on that route, such as the 1.104.0 floor); Bedrock
  forwards only the three portable names, and only on LiteLLM's Converse
  route (a model LiteLLM sends through its invoke route is refused); Google
  AI Studio forwards everything but `"auto"`, which LiteLLM would send as
  `"priority"`; Vertex, on Gemini base models and from LiteLLM 1.112.0 (the
  first release that sends the tier to Vertex as the
  `X-Vertex-AI-LLM-Shared-Request-Type` header), forwards `"priority"` and
  `"flex"` and accepts `"default"`, which LiteLLM sends as a request with no
  tier; it refuses every value under an older LiteLLM (naming 1.112.0 as the
  upgrade), on any other model and for any other name; Cerebras and Ollama
  refuse every tier. The forwarded and translated rows were measured live
  on 2026-11-17 at LiteLLM 1.109.1 on every provider but Moonshot and
  Alibaba, which are unmeasured, and the Vertex row on 2026-12-15 at LiteLLM
  1.113.5 (flex served in location `global`, refused by Vertex with a 400 in
  `us`). The refusals rest on LiteLLM's behaviour, probed offline; the
  Vertex refusal below LiteLLM 1.112.0 also rests on a live 400 (2026-11-17).
  DeepSeek accepts every value and reports no
  served tier, so it is forwarded but not confirmed. The README's per-provider
  table records each result. `testing.TransportRequest` gains `service_tier`,
  the tier the host asked for. The tier is not part of the response cache
  key: requests that differ only in tier share a stored answer, and
  `LLM_CACHE_KEY_VERSION` is unchanged.

- **`ServiceTierUnsupportedError`.** Raised, before the call is logged,
  before the response cache is read and before any request, when the route
  cannot honour the resolved tier, and when a provider's `completion_kwargs()`
  returns a top-level `service_tier`. An `LlmkitError`, in no `LLM_*_ERRORS`
  tuple and never retried. A stream raises it on first iteration.

- **`get_diagnostics_health()` — see whether llmkit's own warnings were
  lost.** Returns a frozen `DiagnosticsHealth` snapshot: `lost`, the
  diagnostics whose logging call raised and was contained since the process
  started (process-wide, never reset), and `last_loss`, a `DiagnosticLoss`
  naming the logger, level, error text and time. It is separate from
  `get_logging_health()`, which counts lost call records; a sink failure
  whose warning is also lost counts in both. Exported from `llmkit` beside
  `get_logging_health` and `LoggingHealth`, and documented in README's
  "Write your own `LogSink`".

- **Configurable structured repair allowance.** `structured_llm_call` and
  `structured_llm_call_sync` accept `schema_repairs`, also settable on
  `LLMCallOptions`: how many in-call schema-repair re-asks instructor may make
  within one outer attempt. It defaults to `DEFAULT_SCHEMA_REPAIRS`, one, so
  existing calls are unchanged. `0` sends once per outer attempt and still
  validates; a malformed answer raises `StructuredOutputError` on the policy's
  validation allowance. Only genuine parse failures are re-asked under any
  allowance: truncation, transport, permanent and JSON Schema engine failures
  still fail fast in-call. Anything but a non-negative `int` (a `bool`, a
  float, a negative value) raises `ValueError` before any request, on every
  call family, matching the `RetryPolicy` count rule.
  The exhausted-repair error now names the re-asks that ran ("after 2 in-call
  repair re-asks", "with no in-call repair") instead of a fixed "after in-call
  repair". The rate limiter still charges one request per outer attempt, the
  response cache does not key on the allowance, and allowances above one are
  verified offline only.

- **Configurable circuit-breaker cooldown.** `RateLimitPolicy` carries
  `breaker_cooldown`, finite positive seconds, defaulting to 30, so each
  provider's breaker uses the cooldown of the policy it runs under. The
  effective value is available on `get_rate_limit_policy(provider)`.

- **Per-provider rate limits.** `RateLimitPolicy` holds every number the rate
  limiter uses (`max_concurrent`, `rpm`, `tpm`, `breaker_cooldown`;
  `DEFAULT_RATE_LIMIT_POLICY` is the shipped one), and
  `configure_rate_limit(overrides={Provider.ANTHROPIC: RateLimitPolicy(...)})`
  gives a provider whose account has different limits its own policy. A
  provider runs under its override if it has one and under the default
  `policy=` otherwise, with no field-level merging, so switching a program to
  another provider applies that provider's budget instead of reusing the
  numbers tuned for the previous account. Override keys are `Provider` members
  or provider instances, resolved to the provider name llmkit's own calls and
  the hand-join functions charge; a string key, a non-policy value, or two keys
  for one provider raises before anything changes. `overrides=` replaces the
  whole map (`{}` removes every override); omitting it keeps the current one.
  `get_rate_limit_policy(provider)` returns the policy one provider runs under.

- **`describe_llm` describes a per-call provider and reports the route's
  decisions.** `describe_llm(provider=...)` takes what a call's `provider=`
  takes: a `Provider` member, built the way a call builds it (from its
  environment variables and default model, after importing LiteLLM so a key in
  `.env` is found), or an instance of one of llmkit's provider classes,
  described as built. A plain string raises the `TypeError` a call raises, as
  does an instance of any other class, a subclass of a shipped class included,
  and passing both `config` and `provider`. `describe_llm()` and
  `describe_llm(config)` are unchanged. `LLMInfo` gains `instructor_mode`,
  `strict_json_schema`, `single_tool_call_per_schema` and
  `supports_tool_choice`, read from the built instance, so Google or Gemini
  Enterprise Agent Platform with `gemini_structured_output="json"` reports
  `Mode.JSON`. The new fields default to `None` ("not reported"), so an
  `LLMInfo` built with only its first five fields still constructs;
  `describe_llm` fills every field.

- **`provider=` takes a `Provider` member.** Every call function, its sync
  form and `LLMCallOptions.provider` accept `provider=Provider.ANTHROPIC`,
  which builds that provider for the call with `make_provider` from its
  environment variables and default model, once per call. LiteLLM, whose
  import loads a `.env` file, is imported first, so the first call of a
  process finds a key kept there as later calls do. A built instance is still
  used unchanged; pass one from `make_provider` when the call needs its own
  key or model.

- **`Provider(value)` ignores case.** `Provider("Ollama")` and
  `Provider("OLLAMA")` are `Provider.OLLAMA`, so a provider name read from a
  settings file parses in one step.

- **Sync forms of the two streams: `text_llm_call_stream_sync` and
  `tool_llm_call_stream_sync`.** Each takes exactly the parameters of its
  async form and returns a plain generator of the same items, fetched one per
  `next()` on llmkit's persistent sync loop, so every call family now has a
  sync form. Retries before the first item, the response cache, the
  per-request `timeout` (bounding each wait for the next item) and the call
  records behave as on the async form. The caller's context is captured when
  the function is called, so enter `capture_llm_records()` or a run scope
  before calling it. Closing the generator, breaking out of a `for` loop over
  it, or dropping it records `STREAM_ABANDONED_ERROR`, as closing the async
  stream does; `shutdown()` cancels a stream waiting on its next item.
  Creating or iterating one on llmkit's own loop thread raises
  `RuntimeError`.

- **`configure_llm_client` takes the config itself.** Pass an
  `LLMClientConfig` directly: `configure_llm_client(LLMClientConfig(...))`.
  Calling it again replaces the registration. The zero-argument callable
  stays supported for a host whose config is resolved late or per context,
  and is still re-read on every provider construction. `None` clears the
  registration, so a test can return llmkit to its unconfigured state, and
  every call returns the previous source (in its stored callable form, or
  `None`) for a teardown to pass back with `configure_llm_client(previous)`.
  Type checkers that report unused call results now flag a bare
  `configure_llm_client(...)` statement; assign the result to `_`.

- **`LlmkitError`, one base for every exception llmkit defines.**
  `except LlmkitError` catches `ServiceUnavailableError`, `CircuitOpenError`,
  `OutputLimitError`, `ToolArgumentError`, `ResultValidationError`,
  `ComposeUnsupportedError`, `ReasoningEffortUnsupportedError`,
  `SchemaEngineError`, the new `LLMClientNotConfiguredError`, and the new
  `StructuredOutputError`, `UnsupportedSchemaError` and
  `ToolChoiceUnsupportedError`. It does not catch third-party transport errors, a
  bare pydantic `ValidationError`, or instructor's `InstructorRetryException`
  around a transport or permanent provider error; the `LLM_*_ERRORS` tuples
  remain the sets for retry-shaped handling. Do not list the base in
  `RetryPolicy.retry_on`: it would re-enable retries for the subclasses that
  deliberately get none.

- **Streamed text and tool calls now record estimated cost.** At stream end,
  use provider-reported cost or LiteLLM pricing over reported token usage,
  preserving cached-token discounts. Unknown prices remain `null`; local
  Ollama streams may record zero. Pricing errors never fail a stream.

- **Per-request `timeout` on every call function and `LLMCallOptions`, enforced
  by llmkit.** Pass seconds to bound each provider round trip. llmkit enforces
  the deadline itself: a round trip still waiting when it expires is cut off
  and raised as a builtin `TimeoutError` reading `no provider response within
  <n>s`, which the default retry policy retries with a fresh deadline. The value
  is also forwarded to LiteLLM, whose own timeout cannot bound an attempt
  alone: it is an HTTP read timeout that a provider keeping the connection
  open without answering never trips, and the OpenAI SDK retries a timed-out
  request inside one call. A timeout that only a provider's
  `completion_kwargs()` supplies is enforced the same way. Unset or `None` sets
  no deadline, sends no timeout keyword, and preserves LiteLLM's default.
  Transport retries, schema-repair re-asks and refused-temperature re-issues
  each get a fresh timeout. A stream's one `timeout` bounds opening the
  request, the wait for the first chunk (a breach there is retried as a fresh
  attempt) and each later chunk wait (a breach there ends the stream,
  unretried); nothing else cuts a stream between chunks, and the consumer's own
  time never counts. A cut attempt counts as a timeout for the rate limiter,
  which treats timeouts as neutral. The fake transport answers under the same
  deadline, so a `Reply(delay=...)` past it raises `TimeoutError` and a host's
  timeout handling can be tested offline. On `structured_llm_call` the timeout
  reaches the caller inside `InstructorRetryException`, as every transport
  error does. A host that bounds attempts with its own `asyncio.timeout` around
  each attempt of an app-owned retry loop can pass `timeout=` instead and let
  llmkit's default retries run.

- **`first_chunk_ms`: time to first chunk on every streamed record.**
  `LLMCallRecord.first_chunk_ms`, the YAML body and the `index.jsonl` line carry
  the time from a streamed attempt's start to the first frame of any kind the
  provider sent, so a stream that waited 100 s and then streamed for 2 s is no
  longer indistinguishable from one that streamed slowly throughout. Like
  `duration_ms` it includes `queue_wait_ms`. It is `null` on buffered records,
  cache hits, and a streamed attempt that received nothing, which is how a
  stream cut off before its first chunk reads. The field is last on
  `LLMCallRecord`, so positional construction is unchanged; a parser that
  pins the index line's key set sees one new key, after `queue_wait_ms`.

- **A dropped `temperature` is now logged.** When a model refuses the
  `temperature` you passed and llmkit re-issues the request without it, the
  `llmkit._litellm` logger now warns the first time each model refuses, naming
  the model and the dropped value; later drops for the same model log at
  DEBUG. The re-issue and the `temperature: null` in the call record are
  unchanged.

- **`get_logging_health()` — see whether log records were lost.** Logging
  failures surfaced only as diagnostic warnings, which a host's logging
  configuration can hide, and the built-in sink swallowed its own failures
  before anything could count them. `get_logging_health()` returns a frozen
  `LoggingHealth` snapshot of the installed sink: `written`, `degraded` (YAML
  written but its index line or housekeeping failed), `handed_off` (a custom
  sink returned normally, which llmkit cannot verify), `failed`, the most
  recent `LoggingFailure` (stage, error text, feature, label, time; never the
  prompt or response) and `last_success_at`. Counts are lock-guarded, bound to
  the installed sink, and reset by every `configure_llm_logging` call.
  Documented in README's "Write your own `LogSink`".

- **`text_llm_call_stream` logs its token usage.** The plain text stream now
  requests `stream_options={"include_usage": True}` on every route, as
  `tool_llm_call_stream` already did, so a stream that runs out, completed or
  truncated, fills the call log's `usage` with the provider's counts and
  debits the tokens-per-minute limiter with the reported total. The yielded
  text deltas are unchanged; the usage frame carries no text. An abandoned
  stream or a mid-stream error still writes `null` usage.

### Changed

- **⚠️ Log retention deletes only files llmkit named.** `LocalYamlLogSink`'s
  retention pass used to delete any `*.yaml` or `index-*.jsonl` file in
  `log_dir` older than `retention_days`, whoever wrote it, so pointing the logs
  at a project directory (`LLMKIT_LOG_DIR=.`) could delete its
  `docker-compose.yaml`. It now deletes a file only when its whole name has a
  shape the sink generates: a record
  `{timestamp}_{feature}_{label}_{uuid8}.yaml`, its hidden `.{record}.part`
  temporary file, or a rotated `index-{timestamp}.jsonl`.

  **Compatibility:** files you keep beside the logs are no longer pruned, so
  they need their own cleanup — including cross-reference YAML such as
  `trace_*.yaml` that used to age out with the records. A foreign file whose
  whole name has the generated shape is still pruned. Records written before
  v0.2.0, which had no `_{uuid8}` suffix, are no longer matched; any left in a
  log directory must be removed by hand.

- **A concurrent index rotation is no longer a housekeeping failure.** When two
  processes sharing a log directory both found `index.jsonl` over
  `max_index_bytes` and the other renamed it first, this process's rename
  raised `FileNotFoundError`, which was reported as a failed prune: a warning
  and a degraded `housekeeping` entry in `get_logging_health()`. It is now
  treated as done. Other rename failures are still reported.

- **A cached answer your `on_result` hook rejects is recorded as its own
  attempt.** Such a pass used to write no record at all. It now writes an
  `ERROR` record with `cache_hit: true` and `cache=hit` in the header,
  `source_call_id` naming the call that stored the answer, `response` the
  rejected answer, `approximate_cost` `0.0`, and `error` the exception your
  hook raised, by its own type rather than the `ResultValidationError` llmkit
  wraps a validation-budget exception in. A hook exception outside
  `validation_retry_on` is recorded and then raised. A request that waited on
  an identical one in flight and rejects both the stored and the in-flight
  answer writes two such records. A cancellation while the store or an
  in-flight request is awaited still writes nothing. Inside an enclosing
  `with_retries` loop, the extra attempt is counted in the loop's ledger.

  **Compatibility:** the provider attempt that follows a rejected hit is now
  numbered after it (attempt 2, or 3 after two rejections) where it used to
  be attempt 1, so per-call attempt numbers shift for calls with a rejected
  hit. `cache_hit` now means the cache supplied the attempt's answer, accepted
  or not, rather than that the cache answered the call, and a record can be
  both `ERROR` and `cache=hit`. A reader that took `cache_hit: true` to mean
  a successful hit must also check `error`.

- **A structured call's transport failure is recorded as the underlying
  error.** `structured_llm_call` records a rate limit, outage, server error or
  timeout as `RateLimitError: …`, `TimeoutError: …` and so on, as the other
  four lanes do, instead of instructor's `InstructorRetryException: …`. The
  raised exception is unchanged.

  **Compatibility:** the `error` text, and the triage key in `index.jsonl`,
  changes for those structured attempts.

- **An answer whose schema cannot dump for the log is recorded as a marker,
  not `null`.** When a custom serializer makes `model_dump()` raise, the
  structured and compose records, and the structured cache-hit record, now
  write `response: {unserializable: <TypeName>, repr: <the first 500
  characters of repr()>}` for the schema instance (without `repr` when
  `repr()` raises too). The answer is still returned.

  **Compatibility:** `response` is no longer `null` for such an attempt, and
  the two warnings now end "recording a fallback" instead of "recording
  response as None".

- **The `.gitignore` seed no longer depends on who created the log
  directory.** At the project-root default `data/llm-logs/`, the sink now
  seeds a `.gitignore` containing `*` whenever none exists: once per sink for
  an existing directory, and on every creation. It used to seed only a
  directory it created itself, so a directory made by a checkout, a `mkdir`
  or an older llmkit stayed unprotected. An existing `.gitignore` is never
  touched, an existing directory is never re-chmodded, and an
  `LLMKIT_LOG_DIR` or explicit directory is still never seeded.

  **Compatibility:** a `.gitignore` can appear in an existing project-root
  log directory. It does not untrack files already committed.

- **Each record is published only once it is complete.** `LocalYamlLogSink`
  writes a record under a hidden temporary name (`.<name>.yaml.part`,
  exclusive-create, `0o600`) and then gives it its `*.yaml` name with a hard
  link that never overwrites, falling back, where hard links are unsupported,
  to a rename once the name is checked free, so no empty or partial `*.yaml`
  is ever visible. A write cut off mid-file (a
  killed process, an interrupt, the exit drain) used to leave a truncated
  `*.yaml` whose header still read `# ok`. Retention sweeps leftover `.part`
  files older than its bound and keeps them under `retention_days=None`.

  **Compatibility:** file names, modes and content are unchanged; a hidden
  `.part` file can now appear in the log directory, and pruning owns that
  name pattern too.

- **Breaking: a `service_tier` in a provider's `completion_kwargs()` is
  refused.** Before the `service_tier` setting existed, a host asked for a
  tier by returning `service_tier` from its own provider subclass's
  `completion_kwargs()`. A top-level `service_tier` there now raises
  `ServiceTierUnsupportedError`, naming the setting, before any request,
  whether or not the setting is also given; a value nested in `extra_body`
  is not inspected. The record's `requested_service_tier` is now the setting
  as the host wrote it, not the value read from the built request.
  **Migration:** remove `service_tier` from `completion_kwargs()` and pass
  it as `LLMClientConfig(service_tier=...)`, `make_provider(...,
  service_tier=...)`, `LLMCallOptions(service_tier=...)` or the call's
  `service_tier=` keyword.

- **Rate limits are keyed by route: a provider built with a `base_url`
  elsewhere gets its own budget and its own name.** Budgets were keyed by the
  provider's name alone, so a compatible endpoint reached through a provider's
  class shared one budget with that provider: Moonshot or Cerebras through
  `OpenAIProvider` queued behind OpenAI's own calls, eight at a time between
  them by default, and all of them were logged as `OpenAI`. A provider built
  with an explicit `base_url` whose host or port differs from the provider's
  own endpoint is now a separate route. Its `name` is the provider's name
  followed by the endpoint's host in brackets, for example
  `OpenAI (api.moonshot.ai)`, with the port included when the URL carries one
  other than its scheme's default (`Ollama (gpu-box:11434)`) and the URL path
  left out. That name is its rate-limit key, so each route has its own
  concurrency, RPM and TPM budgets, adaptive limit and circuit breaker. This
  applies to every provider that accepts a `base_url`: OpenAI, Anthropic,
  Cerebras, DeepSeek, Google AI Studio, Moonshot, Alibaba, OpenRouter and
  Ollama. The provider's
  own endpoint keeps the plain name, however the URL is spelled
  (`https://api.openai.com`, `https://api.openai.com:443/v1/`), and so does an
  endpoint set only by environment variable such as `OPENAI_BASE_URL`. Hosts
  are compared as written, with no name resolution. Two URLs on one host that
  differ only by path share a route. Google AI Studio has no default endpoint
  of its own, so any `base_url` passed to it is a named route. See "One budget
  per endpoint" in the README.

  **Compatibility**, for a provider built with an explicit `base_url` on
  another host or port than the provider's own. Nothing changes for a
  provider on its default endpoint.

  - **The `provider` value changes.** Call records (`LLMCallRecord.provider`,
    in the YAML log body and `index.jsonl`), `describe_llm(...).provider_name`, `TransportRequest.provider` in `llmkit.testing`, and
    llmkit's error messages carry the route name, `OpenAI (api.moonshot.ai)`
    where they carried `OpenAI`. `BackpressureEvent.provider` and
    `CircuitOpenError` carry it lower-cased. Log queries and dashboards that
    match the old value need the new one, and a metric name built from
    `event.provider` now receives spaces, brackets and dots.
  - **Budgets are separate.** A proxy or gateway in front of a provider, a
    compatible endpoint used through another provider's class (Cerebras or
    Moonshot through `OpenAIProvider`, for example), and an Ollama server at
    a non-default address each hold their own budget, apart from the default
    endpoint's. A process that calls both the default endpoint and another
    one through the same class can now have up to `max_concurrent` calls in
    flight on *each*, where it had `max_concurrent` between them. An Ollama
    `base_url` of `http://127.0.0.1:11434` is a different route from the
    default `http://localhost:11434`, because hosts are not resolved.
  - **A member-keyed override no longer covers other endpoints used through
    the same class.** `configure_rate_limit(overrides={Provider.OPENAI: ...})`,
    `get_rate_limit_policy(Provider.OPENAI)` and the hand-join functions
    called with a member now mean OpenAI's own endpoint only. A provider
    built with a `base_url` elsewhere runs under the default `policy` until
    it is given an override keyed by that instance, and is joined by hand by
    passing that instance. A member and an instance on another endpoint may
    appear in one `overrides` map; a member and an instance on the default
    endpoint are still refused as naming one route twice.
  - **One-time cache misses.** The cache key includes the provider's name, so
    answers cached for an affected route under the old name are not found
    after upgrading and are fetched once more. The key already included the
    endpoint, so no answers were shared across endpoints before.

- **Breaking: one overall outer-attempt ceiling.** `RetryPolicy.max_attempts`
  now bounds every outer pass, including mixed transport and validation
  failures. `validation_max_attempts - 1` limits validation-caused retries
  inside that ceiling; neither counter resets when the failure class changes.
  Defaults permit at most three outer attempts and one validation-caused retry.
  `max_attempts=1` now means no outer retry even if validation retries are
  enabled. Buffered and pre-yield streaming retries use the same counting;
  streams still never replay an item already yielded. Instructor repair,
  temperature re-issues and SDK retries remain additional provider requests
  within an outer attempt, so the ceiling is not a request, cost or time cap.

- **Breaking: `configure_rate_limit` takes `policy=` instead of scalar limit
  keywords, and `RateLimitConfig` reports a policy.** The `max_concurrent`,
  `rpm` and `tpm` keywords are removed; replace
  `configure_rate_limit(max_concurrent=4, rpm=3_500)` with
  `configure_rate_limit(policy=RateLimitPolicy(max_concurrent=4, rpm=3_500))`.
  A `policy=` replaces the whole default policy, so carry fields forward with
  `dataclasses.replace(get_rate_limit_config().policy, rpm=...)` where a later
  call used to change one number. `RateLimitConfig` drops its `max_concurrent`,
  `rpm` and `tpm` fields for `policy` (read `get_rate_limit_config().policy.rpm`)
  and gains `overrides`, keyed by provider display name. The `enabled`,
  `adaptive` and `breaker` switches are unchanged.

- **Breaking: `with_retries` takes `policy=` instead of scalar retry keywords.**
  The composable helper now uses `DEFAULT_RETRY_POLICY`, matching ordinary
  calls. Replace `with_retries(fn, max_attempts=5, ...)` with
  `with_retries(fn, policy=RetryPolicy(max_attempts=5, ...))`; use
  `policy=NO_RETRY` for one pass. Permanent and programming errors fail
  immediately by default. Explicit exception overrides and protection against
  nested retry multiplication remain available.

- **Opt-in circuit breakers now recognize provider outages beyond throttles.**
  Connection failures and transient HTTP 500/502/504 errors join the existing
  429/503/529 signals. Adaptive concurrency still reacts only to throttling.
  Caller deadlines and SDK timeouts without an outage HTTP status,
  authentication/validation failures and cancellation are neutral,
  including during recovery probes: a neutral probe releases its claim for
  the next caller without reopening the breaker or declaring recovery.

- **Breaking: `reasoning_effort="disable"` turns thinking off or raises, on
  every route; the new `"lowest"` replaces the old substitution.** On some
  routes `"disable"` used to become a lower effort that still reasons, so
  switching vendors could silently change how much a call reasoned and what
  it cost. Now it either sends the route's off control or raises
  `ReasoningEffortUnsupportedError` before transport, the cache and retries,
  naming the model. **If you relied on the substitution, send `"lowest"`**:
  the least reasoning the route supports, off where the model can turn
  thinking off and its lowest effort otherwise, which is the old `"disable"`
  translation under an honest name. `"disable"` now raises on:
  - Google AI Studio and Vertex: Gemini 3 and later, including the default
    `gemini-3.1-flash-lite`, and `gemini-2.5-pro` (previously LiteLLM's
    lowest thinking level, silently). Vertex partner models are not covered
    and forward the value unchanged.
  - OpenRouter: Gemini 3 and later, including the default
    `google/gemini-3.1-flash-lite`, and `google/gemini-2.5-pro` (previously
    `"minimal"`).
  - Cerebras: gpt-oss models, including the default `gpt-oss-120b`
    (previously `"low"`).
  - Ollama: gpt-oss models, whose literal `think: "disable"` the server
    rejects. On other Ollama models llmkit sends the server's off control,
    which a model that cannot stop thinking may ignore.

  Anthropic, Bedrock and OpenAI already raised where they could not turn
  thinking off; their errors now suggest `"lowest"` where it would work.
  DeepSeek is unchanged. Third-party providers that do not override
  `reasoning_kwargs` keep their behaviour, and receive `"lowest"` as
  `"disable"`. `LLM_CACHE_KEY_VERSION` is now 5, so an answer cached while
  `"disable"` was substituted is not replayed for a request that now turns
  thinking off or raises.

- **Each wrong way of naming a provider fails before transport, naming the
  fix.** A plain string as a call's `provider=` (`provider="openai"`), which
  used to fail inside the first attempt with an `AttributeError`, raises
  `TypeError` naming the member it parses to (`Provider.OPENAI`) and
  `make_provider`, before any attempt is made or logged. `LLMClientConfig`
  given a non-member raises `TypeError` at construction naming
  `Provider(value)`, and so does `make_provider`; a lowercase string used to
  work by accident and any other spelling failed in `build_provider` with an
  `AssertionError`. An unknown name given to `Provider(...)` raises
  `ValueError` listing every member. A per-call member whose key or extra is
  missing raises that error before the first attempt and never runs on the
  registered provider. **Migration:** `LLMClientConfig(provider="ollama")`
  becomes `LLMClientConfig(provider=Provider("ollama"))`.

- **The missing-key error names the per-call remedy.** It now reads "set
  `LLMClientConfig.api_key`, pass `make_provider(..., api_key=...)` for one
  call, or set the `ANTHROPIC_API_KEY` environment variable" (with the
  provider's own variable); its prefix "requires an API key and none is
  configured" is unchanged.

- **Breaking: `rate_limit_acquire_async` and `rate_limit_acquire_sync` take a
  `Provider` member or a provider instance, not a string.** A member joins
  the budget llmkit's own calls on that provider charge, and an instance joins
  the budget of its `name`, so a host can no longer land on a separate budget
  by spelling the provider name differently. A string, or any other type,
  raises `TypeError` before the limiter is touched. A host that already
  passed `Provider.GOOGLE`, `Provider.BEDROCK` or `Provider.VERTEX` was
  charged an orphan budget under the member's value (`"google"`, `"bedrock"`,
  `"vertex"`) instead of the provider name llmkit's calls charge (`"Google AI
  Studio"`, `"AWS Bedrock"`, `"Google Agent Platform"`); it now shares that
  provider's one budget, circuit breaker and adaptive limit with llmkit's own
  calls. **Migration:** `rate_limit_acquire_sync("openai")` becomes
  `rate_limit_acquire_sync(Provider.OPENAI)`; a host-defined provider passes
  its instance.

- **`tool_choice="auto"` now runs on Ollama, and the other values are refused
  before the first attempt with `ToolChoiceUnsupportedError`.** Ollama's
  route does not support `tool_choice`: LiteLLM drops the field and the model
  decides, which is what `"auto"` asks for, so `"auto"` is now sent (and
  recorded) unchanged. `"none"`, `"required"` and `ToolName(...)` would be
  dropped silently, so `tool_llm_call`, `tool_llm_call_stream` and their sync
  forms raise the new `ToolChoiceUnsupportedError` for them before the first
  attempt: no request, no retry, no call record. It used to be a bare
  `ValueError` raised inside the attempt, for every value including `"auto"`,
  and logged as a failed attempt. The new class subclasses `LlmkitError` and
  `ValueError`, so an existing `except ValueError` keeps catching it, and it is
  outside `LLM_RECOVERABLE_ERRORS`.

- **The documentation treats switching provider per call as a normal use.**
  The README's "Switching provider per call" section (formerly "Constructing
  a provider for a per-call override") adds an example comparing vendors side
  by side with no global config, and a new "Switching provider for a whole
  program" passage states which config fields change, which must go, and how
  the same model is spelled on OpenRouter. The quick start now switches
  provider with one field. Corrected along the way: a call with a per-call
  `provider=` takes `model` and `reasoning_effort` from that provider, not
  from the registered config, which the README and docstrings said it
  inherited; Google's Agent Platform falls back to LiteLLM's `us-central1`,
  which does not serve the default model, when no location is set.

- **Breaking: a structured answer that fails validation raises
  `StructuredOutputError`.** `structured_llm_call` and its sync form used to
  raise instructor's `InstructorRetryException` when the answer still failed
  validation after the in-call repair re-ask; `tool_llm_call` with
  `output_schema=` raised `ResultValidationError` for a final answer that did
  not validate or a turn with neither tool calls nor text. Both lanes now
  raise llmkit's `StructuredOutputError`, a `LlmkitError` carrying
  `schema_name`, the failed answer as `raw_text`, pydantic's field errors as
  `errors`, and the `attempt`, `model` and `provider`; instructor's original
  is on `__cause__`. It joins `LLM_SCHEMA_ERRORS`, so `except
  LLM_RECOVERABLE_ERRORS` and the default validation budget still cover it.
  A transport or permanent provider failure keeps instructor's wrapper, so
  `underlying_provider_error`, `Retry-After` handling and throttle detection
  are unchanged. To migrate, catch `StructuredOutputError` where you caught
  `InstructorRetryException` around a validation failure, or
  `ResultValidationError` around a compose call. On `structured_llm_call`, a
  custom `RetryPolicy(validation_retry_on=...)` that lists
  `InstructorRetryException` without `StructuredOutputError` no longer
  re-asks a failed answer across calls; add the new type to keep that retry.
  A compose call's final answer is re-asked within `validation_max_attempts`
  whatever `validation_retry_on` lists, as before. The log
  record's `error` for such an attempt now starts with
  `StructuredOutputError:`, which changes the triage key in `index.jsonl`.

- **Breaking: every lane validates in pydantic's strict JSON mode.** The
  structured call was strict only by instructor's default; the compose final
  answer, a cache hit and tool arguments were lax. Now all four are strict,
  with `strict=True` passed to instructor explicitly, so one answer validates
  the same way everywhere. Strict JSON rejects coercions such as `"1"` to an
  `int`, `1.0` to an `int` and `"yes"` to a `bool`, and still accepts JSON's
  string forms of datetimes, dates, UUIDs, enums and decimals. Tool arguments
  are now validated from the raw JSON string, so a `strict=True` model's
  datetime and enum fields accept their JSON strings there too. A tool or
  compose answer that relied on coercion now fails validation and is re-asked
  on the validation budget.

- **Breaking: a structured answer is validated once and returned as exactly
  your class.** The call used to rebuild instructor's answer by serializing it
  and validating the result again, which ran a transforming validator twice,
  let a lossy serializer change the returned value (a `SecretStr` came back as
  its mask), dropped `model_fields_set`, and for a schema that could not
  round-trip returned instructor's subclass with a warning. Now your class
  validates the provider's answer text once, the same step a cache hit takes,
  so whatever your validators and `model_post_init` build is built for the
  object you receive. instructor still validates the same text first to
  drive its repair re-ask, so a validator with side effects runs twice per
  paid answer, as before. The response cache stores that answer text and
  validates a hit from it with the same strict rule, so a hit equals its paid
  answer and schemas that could not round-trip are cached too. A host
  provider whose mode answers outside the message content (such as
  `Mode.TOOLS`) has no answer text, so its answers are not cached. A stored entry that fails to decode is a miss with a
  warning. `LLM_CACHE_KEY_VERSION` is 5 (this release also moves it for the
  `reasoning_effort` and input-ownership corrections above), so entries stored by earlier releases
  miss once. This corrects the 0.13.0 notes, which said a paid
  answer equals its cache hit and that such a schema is never cached; neither
  held for every schema.

- **Breaking: an `output_schema` no lane can honour raises
  `UnsupportedSchemaError` before any request.** The new `LlmkitError` (also a
  `TypeError`) covers a schema that is not a pydantic `BaseModel` subclass,
  which used to fail with an incidental `AttributeError`; one of instructor's
  DSL classes (`IterableModel`, `Partial`, a simple-type adapter), which
  returned a list on the structured lane after a paid request and was accepted
  on the compose lane; and a schema that declares an instructor
  `async_field_validator` or `async_model_validator`, on itself, a base or a
  nested field model. No lane runs those validators: the structured call
  raised `ValueError` before any request, the compose lane and instructor
  1.16.0 skipped them silently. The 0.8.0 note about re-asking an
  `AsyncValidationError` no longer applies, because no supported path can
  raise one. Import it from `llmkit`.

- **Breaking: `on_result` hooks must return `None`, and async hooks are
  awaited.** An `async def` hook used to return a coroutine nobody awaited,
  so its rejection never happened; a hook returning `False` was ignored. Now
  an awaitable result is awaited, and any other value that is not `None`
  raises `TypeError`. The parameter is typed
  `Callable[[T], Awaitable[None] | None]`, so a type checker flags a predicate
  hook. On a cache hit, an exception the call would re-roll on
  (`ResultValidationError`, or one in the policy's `validation_retry_on`
  such as a pydantic `ValidationError`) makes the hit a miss, as before; any
  other exception now propagates without a paid request, where it was logged
  as a cache decode failure and cost one. A hook that mutates the instance no
  longer changes what is stored.

- **A provider response with no choices raises `StructuredOutputError`.**
  instructor's repair step crashed with `IndexError` on such a response, which
  llmkit treated as a permanent error after one request. It is now a failed
  structured answer with `raw_text` `None`, re-asked on the validation budget.
  `llmkit.testing.Reply(no_choice=True)` simulates it; a compose call given
  it raises `StructuredOutputError`, and text and plain tool calls see an
  empty answer.

- **OpenRouter's strict upgrade skips schemas OpenAI-served endpoints
  reject.** The upgrade to `strict: true` now also stays off when any nested
  object is open or any object's `required` omits a property, the shape of a
  hand-written nested or defaulted model. Measured live: OpenAI-served
  OpenRouter endpoints answered HTTP 400 to both under strict and validated
  them sent non-strict. Such schemas are validated locally, as before.

- **A compose answer whose schema cannot dump for the log is still
  returned.** A raising serializer on the output schema used to escape from
  the log write after a valid final answer; the record now writes the
  `unserializable` marker described above, with a warning, as the structured
  lane does.

- **Breaking: a compose call's truncated final answer raises
  `OutputLimitError`.**
  `tool_llm_call` with `output_schema=` used to treat a final answer cut off
  by the output-token limit (`finish_reason="length"`) as a validation
  failure and re-ask it on the validation budget, where an identical budget
  can only truncate again, and returned it as `parsed` when the cut-off text
  happened to validate. It now raises `OutputLimitError` with the partial
  answer on `diagnostics`, never retried by default, and logs
  `partial_text`, `output_limit` and `usage` as the structured and text lanes
  do. A turn that requested tools still reports the reason as `stop_reason`.
  Catch `OutputLimitError` around a compose call as well as
  `StructuredOutputError`: `except StructuredOutputError` does not catch a
  truncation.

- **`tool_llm_call_sync` declares its parameters.** It used to accept
  `*args, **kwargs` and forward them, so introspection, editors and runtime
  argument errors saw no keywords. It now lists the same parameters as
  `tool_llm_call`, and a new test compares every sync form's signature with
  its async form's, so a keyword added to one side alone fails the suite.

- **Breaking: JSON-schema contracts now return schema-backed root models.**
  `model_from_json_schema` validates an immutable snapshot with `jsonschema`
  (draft-07, 2019-09, or 2020-12; default 2020-12), replacing the handwritten
  field translator and its silently dropped constraints. Construct with
  `Model.model_validate({...})`, access values with `.root["name"]`, and use
  `model_dump()` for the JSON object. Nested values are plain dicts/lists;
  generated property `model_fields` no longer exist. Explicit nulls survive
  default serialization, absent keys stay absent, extras follow the schema,
  and defaults never populate values. `exclude_none` no longer selects an
  llmkit optional-null policy. Object roots remain required. Formats remain
  annotations by default; `assert_formats=True` requires available checkers.
  Unavailable/recursive references and unsupported dialects fail at construction.
  Provider guidance is a separate copy; original schema and policy also identify
  cache entries. Engine faults raise `SchemaEngineError` without repair retries.
  Caller-written Pydantic models retain their interface and cache keys.

- **Breaking: `configure_rate_limit` keeps the settings a call omits.** Each
  call used to reset every dimension to its default, so a host that set
  `configure_rate_limit(rpm=3_500)` at startup and
  `configure_rate_limit(breaker=True)` later silently lost its RPM ceiling. Now
  every parameter defaults to `UNSET`, and a call changes only the keywords it
  passes: `policy=`, `overrides=` and each switch are kept when omitted (a
  `policy=` replaces the whole default policy; see the `RateLimitPolicy` entry
  above). Every call still clears the per-provider limiter state. **Migration:** a call that relied on the
  reset to restore a default now passes that value explicitly, for example
  `configure_rate_limit(adaptive=True, breaker=False)`.

- **`instructor` is now declared `>=1.17.0,<2`** (was `>=1.15.4,<2`). Before
  1.16.0, instructor's `Mode.JSON` handler appended its schema instruction to
  the caller's own system message. A retried structured call on a `Mode.JSON`
  provider (DeepSeek, or Gemini with `gemini_structured_output="json"`)
  therefore re-sent the schema once more per attempt, through llmkit's own
  retry and through an outer `with_retries` alike, and left the caller's
  messages edited afterwards. 1.16.0 edits a copy. A test on `llmkit.testing`
  now retries such a call both ways and fails if any attempt carries the
  schema more than once or the caller's messages change. A project that pinned
  `instructor>=1.16.0` itself to avoid this can drop that constraint once it
  requires this release. The floor is 1.17.0 because 1.16.0 silently skips a
  schema's instructor async validators, so the call returned an instance the
  validator would have rejected; llmkit now refuses such a schema itself (see
  `UnsupportedSchemaError` below).

- The registry now writes through `LocalYamlLogSink` with an internal
  outcome-reporting method instead of `write_returning_path`, so a subclass
  that overrides `write_returning_path` is no longer called by the configured
  write path. Direct calls to `write` and `write_returning_path` behave as
  before.

- **Breaking: the sync wrappers no longer impose a 600-second whole-call
  ceiling.** `structured_llm_call_sync`, `text_llm_call_sync` and
  `tool_llm_call_sync` used to wait at most 600 seconds at the sync bridge and
  then cancel the call with a builtin `TimeoutError`, a limit the async calls
  do not have; it could expire while transport retries were still within
  their budget. A sync call is now bounded exactly as its async form is, by
  the per-request `timeout` and the retry budget. `run_sync` itself keeps its
  600-second default for direct callers, and the loop-on-loop fallback's
  logging drains now have their own 10-second bound. **Migration:** a caller
  that relied on the ceiling passes `timeout=` per request, or wraps the call
  in its own deadline.

### Removed

- **Breaking: `stream_text_with_log` is removed.** The pre-1.0 name for
  `text_llm_call_stream` warned `DeprecationWarning` since its rename and was
  scheduled for removal; it goes in this breaking release rather than waiting
  for 1.0. **Migration:** call `text_llm_call_stream` with the same arguments.

- **Breaking: `OpenRouterProvider` no longer accepts `require_parameters`.**
  The keyword was a direct-construction-only way to turn off OpenRouter's
  `provider.require_parameters` routing preference, which keeps a structured
  request off serving endpoints that ignore its schema and return free-form
  JSON. Whether the schema is enforced is a correctness decision, so the
  preference is now always sent. **Migration:** drop the keyword; a host that
  needs wider routing subclasses `OpenRouterProvider` and overrides
  `completion_kwargs`.

### Fixed

- **Backpressure callbacks can no longer strand recovery probes.** Both
  mechanisms record a completed probe's outcome before invoking callbacks, so
  cancellation, process interrupts or a failing diagnostic logger cannot leave
  the probe claimed. An interrupted admission callback also releases its claim.
  Cancellation during acquisition continues to refund an acquired RPM token.

- **A cancelled structured or text attempt is recorded as cancelled.** An
  `asyncio.CancelledError` reaching a buffered structured or text attempt (a
  host's `asyncio.timeout` around the call, a cancelled task) bypassed the
  error handler, so the attempt was recorded with `error=None, response=None`,
  the shape of a success that returned nothing. It now records
  `"CancelledError"`, as the tool lane already did, and the YAML verdict reads
  `# ERROR`. Every family now formats `error` the same way: the bare type name
  when the exception has no message, never `"<Type>: "`.

- **A host-driven stream retry keeps one `call_id`.** A host that re-ran a
  stream function from an attempt factory under `llmkit.retry.with_retries_stream`
  got a fresh `call_id` and `attempt: 1` on every attempt, and a response-cache
  lookup each time. The stream loop now carries the same call ledger as
  `with_retries`, so those attempts share one `call_id` with a rising `attempt`,
  and only the first reads the cache. llmkit's own stream retries already did.

- **A stream cut off at its deadline releases the provider response.** A stream
  attempt that ended early left LiteLLM's stream wrapper unclosed until garbage
  collection; llmkit now closes it on every exit.

- **A temperature OpenRouter refuses is dropped, as on every other route.**
  Every OpenRouter request carries `provider.require_parameters`, so on a model
  none of whose endpoints accepts a temperature (measured 2026-11-03 on
  `openai/gpt-6-luna`), an explicit `temperature=` failed the call with
  `litellm.NotFoundError`: "No endpoints found that can handle the requested
  parameters", routing failed at `Filter by Parameters`. llmkit's one-time
  re-issue without the temperature matched only a 400, so it never fired. It
  now also matches that OpenRouter 404 when the request carried a temperature:
  the call runs at the model's own sampling, the record shows
  `temperature: null`, and the first drop per model logs a warning. When some
  other parameter was the one filtered, the re-issue meets the same 404 and the
  original is raised. OpenRouter's retired-model 404 is never re-issued.

- **The compose form of `tool_llm_call` names a broken provider config
  instead of blaming the provider.** With a registered config that would not
  build (a missing API key, a config field the provider does not read, a
  missing optional extra), `tool_llm_call(..., output_schema=...)` raised
  `ComposeUnsupportedError`, saying "the configured provider does not support
  combining tools with an output schema". It now raises the build's own error
  before any request and without a call record. A key kept only in a `.env`
  file used to hit this, because nothing had loaded the file yet; the call now
  reports the missing key. A provider that builds but cannot compose still
  raises `ComposeUnsupportedError`.

- **A call made before `configure_llm_client` now fails before its first
  attempt, and says so.** It used to run the retry loop, log a failed attempt,
  and, on the compose form of `tool_llm_call`, report
  `ComposeUnsupportedError` about "the configured provider" instead. Every
  call function now raises `LLMClientNotConfiguredError` up front when it has
  neither a registered config nor a per-call `provider=`; a stream raises it
  on its first iteration. The class subclasses `RuntimeError`, so existing
  handlers keep working.

- **`reasoning_effort="disable"` on DeepSeek now turns thinking off.** It used
  to reach LiteLLM unchanged, and LiteLLM's DeepSeek route turns thinking on
  for every effort except `"none"`, so a call asking for no reasoning got
  reasoning. DeepSeek now sends `"none"` for `"disable"`, on `deepseek-chat`
  and `deepseek-reasoner` alike. Every other value passes through unchanged.

- `model_json_schema` on llmkit's schema-backed models accepts
  `by_alias=None`, matching pydantic 2.14's signature. Guidance now comes from
  the original schema snapshot rather than generated property fields.

- A streamed call no longer logs `approximate_cost: 0.0`. LiteLLM versions
  measured at the time left a stream's cost at a `0.0` placeholder, so
  `tool_llm_call_stream` recorded every paid turn as free, the value a cache
  hit records. Both streams now record `null`, as for any call whose cost the
  provider does not report.
  Upstream follow-up (2026-12-04): [LiteLLM #55723](https://github.com/BerriAI/litellm/pull/55723)
  merged on December 3 and closed [#49369](https://github.com/BerriAI/litellm/issues/49369),
  updating the wrapper cost after full stream exhaustion. llmkit now prices
  streams from raw usage (see the later stream-pricing entry above) and keeps
  that compatibility path while its dependency floor permits affected versions.

## [0.13.0] — 2026-10-28

### Fixed

- Translate `reasoning_effort="disable"` to `"none"` on Anthropic and Bedrock,
  turning thinking off where supported. Models LiteLLM identifies as always-on
  raise the exported `ReasoningEffortUnsupportedError` before transport, with
  a steer to `"low"`. Unknown metadata permits the translation. Other efforts
  pass through unchanged; OpenAI's vocabulary remains untranslated.
- `structured_llm_call` and `structured_llm_call_sync` return an instance of
  the `output_schema` class itself. A paid answer used to be an instance of a
  subclass that instructor generates from the schema, which compared unequal
  to an equal-valued instance of the schema and to the same answer served from
  the response cache. Paid answers, cache hits and the `on_result` hook now
  all see the schema class, so `==` between them holds. A schema that cannot
  survive its own JSON round trip (a raising `@model_serializer`, a required
  field with `exclude=True`) keeps the parser's instance and logs a warning;
  such a schema is never cached, so it has no hit to compare against.

### Added

- **`llmkit.testing`: a supported fake transport for testing apps built on
  llmkit.** `install(fake)` (a `with` / `async with` context manager) answers
  every provider round trip with your function or coroutine function, which
  receives a frozen `TransportRequest` carrying the call's `feature`, `label`,
  kind, `call_id`, `attempt`, prompt, schema or tools, and effective model
  settings, and returns a `Reply` (`Reply.text`, `Reply.json`, tool calls via
  `FakeToolCall`, streamed chunks, usage, cost, and a `delay`). All five call
  kinds are covered, sync and async. The fake plugs in inside the rate-limiter
  slot, so `rate_limit_error()`, `service_unavailable_error()`,
  `server_error()` and `timeout_error()` drive the real retry, `Retry-After`
  back-off, adaptive concurrency and circuit breaker. Cache hits and shared
  in-flight requests never reach the fake. Patching `llmkit._litellm` (its
  transport coroutines, `_acompletion`, or `litellm.acompletion` through it)
  is unsupported: those are internal test seams that change without notice,
  and `llmkit.testing` is the supported replacement. Supersedes
  [#43](https://github.com/OMGBrews/llmkit/issues/43).
- **Cerebras as a provider.** `Provider.CEREBRAS` / `CerebrasProvider`
  (`cerebras/` LiteLLM prefix) calls Cerebras's OpenAI-compatible API on a
  first-party key, with no extra dependency. The key resolves from `api_key`,
  else `CEREBRAS_API_KEY`; the endpoint from `base_url`, else
  `CEREBRAS_API_BASE`, else `https://api.cerebras.ai/v1`. The default model is
  `gpt-oss-120b`; `qwen-3.8-27b` is the other shared-inference model. Structured
  output is pinned to `instructor.Mode.JSON_SCHEMA` without the strict upgrade,
  measured live. Combining tools with an output schema is not supported
  (`gpt-oss-120b` rejects it), so `tool_llm_call(..., output_schema=...)` raises
  `ComposeUnsupportedError` with the two-step steer. The portable
  `reasoning_effort="disable"` becomes Cerebras's `none`, or `low` on gpt-oss
  models, which cannot disable reasoning.

### Changed

- **Breaking: text calls raise `OutputLimitError` when the provider truncates
  the answer.** `text_llm_call`, `text_llm_call_sync` and
  `text_llm_call_stream` used to return text cut off at the output-token limit
  as if it were complete. When the provider explicitly reports
  `finish_reason="length"` they now raise `OutputLimitError`, as
  `structured_llm_call` already did; a missing or any other finish reason is
  still a normal answer, and successful calls return the same types as before.
  The cut-off text is on `exc.diagnostics.partial_text`, with the finish reason
  and whatever token counts the provider reported, and in the call log's
  `partial_text` and `output_limit` fields. A stream yields every chunk it
  received and then raises from the iteration, after its usage is recorded.
  The error is never retried by default and never cached. Listing it in
  `retry_on` retries a buffered call or a stream that yielded nothing; a stream
  that has yielded text is never replayed. `OutputLimitError`'s message now
  reads `completion for model ...` rather than `structured completion for
  model ...`; its constructor is unchanged. Tool calls still report the reason
  as `stop_reason`. **Migration:** to keep using a partial answer, catch the
  error and read the partial text:

  ```python
  try:
      text = await text_llm_call(prompt, feature="drafting", max_tokens=400)
  except OutputLimitError as exc:
      text = exc.diagnostics.partial_text if exc.diagnostics else ""
  ```

  For a stream, wrap the `async for` loop rather than the call: the chunks you
  already received are the partial answer. Code that catches
  `LLM_RECOVERABLE_ERRORS` already catches the new error. A test that drove a
  fake with `Reply(..., finish_reason="length")` against a text call and
  expected the partial text back must now expect the error.
- **The response-cache key version is now 2 (`LLM_CACHE_KEY_VERSION`).** An
  entry stored by an earlier version records no stop reason, so it could hold a
  truncated text answer that would now be replayed as complete. Every existing
  entry — structured ones included, because the version is shared — misses
  once and is replaced by the next successful answer. llmkit does not delete
  or rewrite your stored entries; a store you own may drop version-1 keys at
  its convenience.
- **Google's provider display name is now `"Google Agent Platform"` (previously
  `"Google Vertex AI"`).** The new label appears in call-log `provider:` fields,
  the JSONL index, `describe_llm().provider_name`, error messages that name the
  provider, rate-limiter keys, and cache keys. Existing Vertex cache entries
  miss once. Hosts passing the old name to `rate_limit_acquire_async` or
  `rate_limit_acquire_sync` must pass `"Google Agent Platform"`; hosts comparing
  `CircuitOpenError.provider` must use the casefolded `"google agent platform"`.
  Prose and docstrings now use Gemini Enterprise Agent Platform (formerly
  Vertex AI), then Google's Agent Platform. The `vertex` provider key,
  `Provider.VERTEX`, `vertex_project` / `vertex_location` arguments,
  `omg-llmkit[vertex]` extra, and `VertexProvider` symbol are unchanged:
  LiteLLM's `vertex_ai/` prefix, Google's `aiplatform.googleapis.com` host, and
  the `VERTEXAI_*` environment variables retain their wire-level names.

- **A temperature the model refuses is omitted on one re-issue instead of
  failing the call.** LiteLLM refuses any `temperature` but `1` on GPT-5
  models whose effective reasoning effort is not `none` (including
  `gpt-5-mini` with no `reasoning_effort` passed) and on Claude 5.5-era models
  on the Anthropic and Bedrock routes, and a provider may refuse it with an
  HTTP 400 of its own. When either refusal names `temperature`, every call
  lane now re-issues the request exactly once with LiteLLM's per-call
  `additional_drop_params=["temperature"]`, so `temperature=0.0` runs at the
  model's own sampling without a host setting the process-global
  `litellm.drop_params`. If the re-issue fails too, the original refusal is
  raised. `LLMCallRecord.temperature` records what was sent, so a dropped call
  logs `temperature: null`; a cache hit records the requested value, and the
  cache key keeps keying on it. This supersedes the 0.11.0 entry's promise
  that an explicit temperature is "forwarded unchanged on every provider" and
  "a model that rejects it fails loudly". A host that sets the global
  `litellm.drop_params` gets LiteLLM's silent drop instead, and its records
  show the requested value.

### Fixed

- **Structured output on the Anthropic and Bedrock routes asks for one tool
  call per schema.** On Bedrock models that LiteLLM serves without native
  structured output, such as `global.anthropic.claude-sonnet-5-5`, the schema
  travels as a synthetic tool. With thinking on, the model occasionally called
  it twice and split one answer across the two calls; LiteLLM kept only the
  first, so validation failed and the re-ask started from half an answer. This
  was measured at 2 of 300 calls with `reasoning_effort="low"`. `structured_llm_call`
  and its variants now send `parallel_tool_calls=False` on these two providers,
  which LiteLLM maps to Anthropic's `disable_parallel_tool_use`. Other
  providers' requests and the text, stream and tool-calling functions are
  unchanged. A reported Bedrock 400 on the re-ask after such a split was not
  reproduced at the declared dependency floor or later, and the live suite now
  pins that a Bedrock re-ask is accepted.
- **Tool calls work on LiteLLM 1.106.0–1.106.2 without the `mcp` package.**
  Those releases import `mcp`, which ships only in LiteLLM's `mcp` and `proxy`
  extras, on every completion that carries `tools`, so on a plain install
  `tool_llm_call` and `tool_llm_call_stream` failed before anything was sent
  with `APIConnectionError: ... No module named 'mcp'`
  ([BerriAI/litellm#46045](https://github.com/BerriAI/litellm/issues/46045)).
  llmkit now passes LiteLLM's per-call `_skip_mcp_handler=True` on every
  request carrying tools, so LiteLLM skips the proxy MCP gateway check that
  imports it. That is safe because llmkit sends only function tools, which the
  check classifies as non-MCP anyway. No `mcp` install or `litellm[mcp]` extra
  is needed, and the supported LiteLLM range is unchanged. LiteLLM has fixed
  the import on its `main` branch
  ([BerriAI/litellm#45961](https://github.com/BerriAI/litellm/pull/45961)),
  after which the switch is redundant but harmless.

## [0.12.0] — 2026-10-10

### Added

- **An opt-in, host-pluggable response cache for the buffered calls and the
  plain text stream.** `configure_llm_cache(cache)` installs a store, and
  `structured_llm_call`, `text_llm_call`, their `_sync` forms and
  `text_llm_call_stream` then answer a request whose fingerprint an earlier
  successful call stored, without a provider call, a rate-limiter slot or any
  retry budget. A streamed and a buffered text request share one key, so
  either answers the other; a streamed hit replays the stored text as a
  single chunk, and a stream is stored only when it runs to completion — one
  its consumer abandons stores nothing. Identical buffered requests in flight
  at once in one process share one provider call (streams take no part, so
  identical streams each pay and a stream never holds up a buffered call); if that call fails or is
  cancelled, each waiting call goes to the provider itself. Only an answer
  that comes back cleanly is stored — never a raised attempt, an answer
  `on_result` rejected, or a truncated one. A stored answer still passes
  through `on_result`, and a rejection there sends the call to the provider.
  A pass an enclosing `with_retries` loop re-runs skips the lookup, so the
  re-roll pattern keeps getting new samples. Opt one call out with
  `cache=False`, on the call or on the new `LLMCallOptions.cache` field —
  for a stream, which has no `on_result`, the way to ask for a fresh sample. The
  host supplies the store: `LLMCache` is a protocol of two async methods,
  `get(key)` and `set(key, entry)`, over a plain-string `LLMCacheEntry`, and
  `InMemoryLLMCache` is the bounded in-process LRU reference store.
  `llm_cache_key` is the public fingerprint: a sha256 over the provider name,
  the routed model, the provider's endpoint settings (`api_base`,
  `extra_body`, `aws_region_name`, `vertex_project`, `vertex_location`; never
  a credential), the messages as sent, the output schema's JSON schema
  (field order included) or `"text"`, `temperature`, `max_tokens`, the
  effective reasoning effort, and for a structured call the structured-output
  mode and strict-schema flag, versioned by
  `llmkit.cache.LLM_CACHE_KEY_VERSION`. A store that raises, or a request
  that cannot be fingerprinted, never fails a call: it proceeds as a miss
  with one warning on the `llmkit.cache` logger. With no cache configured,
  the default, every request is unchanged.
- **The call log shows cache hits.** `LLMCallRecord` gains `cache_hit`
  (`False` by default) and `source_call_id` (the paid call a hit's answer
  came from). A hit record has its own `call_id`, `approximate_cost` `0.0`,
  and `usage` and `queue_wait_ms` `null`. The per-call YAML writes both
  fields, its second header line ends `cache=hit` on a hit (the first line
  is unchanged), and every `index.jsonl` line gains a `cache_hit` key — a
  parser that pins the line's exact key set needs to admit it.

### Changed

- **Structured and buffered text calls log their token usage.** The call
  log's `usage` field (`prompt_tokens` / `completion_tokens` /
  `total_tokens`, each `null` when the provider did not report it) was filled
  only by the tool lanes; `structured_llm_call` and `text_llm_call` (and their
  `_sync` forms) now fill it from the same response they already read to debit
  the tokens-per-minute limiter, so a successful call no longer logs fewer
  token facts than a truncated one. A truncated structured attempt carries the
  same counts in `usage` as in `output_limit`; an attempt whose result an
  `on_result` hook rejected keeps its counts; any other failed attempt still
  writes `null`. `text_llm_call_stream` does not ask the provider for usage
  and still writes `null`. `index.jsonl` is unchanged and does not carry
  `usage`.

## [0.11.0] — 2026-10-08

### Added

- **Output-limit truncations keep their evidence.** When a structured call is
  cut off by its output-token limit, the raised `OutputLimitError` now carries
  `diagnostics`, a new `OutputLimitDiagnostics` holding the unfinished answer
  (`partial_text`), `finish_reason`, and `prompt_tokens` /
  `completion_tokens` / `total_tokens` / `reasoning_tokens`; any of them is
  `None` when the completion did not report it. The call log records the same
  values: `LLMCallRecord` gains `output_limit` (the finish reason and token
  counts) and `partial_text`, written to the per-call YAML as an
  `output_limit:` mapping beside `usage` and a `partial_text:` key just before
  `response`. Both are `null` on every attempt that was not truncated, and
  `response` stays `null` on one that was. To investigate a truncation, find
  the `OutputLimitError` lines in `index.jsonl` (which does not carry the new
  fields), open each attempt's YAML and read `partial_text` to judge whether
  the answer needed more room or the model was looping. `completion_tokens`
  can include reasoning tokens, and a `reasoning_tokens` of `0` may mean the
  provider did not break them out. The guidance no longer says a count at the
  cap means "raise it". `OutputLimitError(...)` keeps its constructor, and
  fail-fast stays the default.

### Changed

- **Breaking: llmkit no longer sends a default `temperature`, on any
  provider.** `DEFAULT_TEMPERATURE` is now `None` (it was `0.2`), so a call
  that sets no temperature anywhere sends no `temperature` field and the
  provider's own default sampling applies. Google has announced that its
  upcoming Gemini models will reject requests carrying `temperature`, `top_p`
  or `top_k` with an error, and the old default would have made every default
  Gemini call fail. **If you relied on `0.2`, pass `temperature=0.2`** (or set
  it on your `LLMCallOptions`). An explicit temperature is still forwarded
  unchanged on every provider, Gemini included — llmkit neither drops it nor
  warns, so a model that rejects it fails loudly. `temperature=None` stays
  accepted and now means the same as leaving it unset, and
  `LLMCallRecord.temperature` is `None` (`temperature: null` in the YAML sink)
  for a default call. On Gemini 3 via Google AI Studio or Vertex AI, LiteLLM
  still re-inserts `temperature = 1.0` when none is sent, so a default call's
  wire value moves from `0.2` to `1.0` (Google's recommended value, and a no-op
  since Gemini 3.6) and LiteLLM's per-call `DeprecationWarning` disappears.
  Callers that pass `temperature=1.0` only to follow Gemini 3 guidance —
  PIA-Maker's `stop-sending-temperature-to-gemini-3x` task, for one — can now
  stop passing it.
- **LiteLLM floor raised to `litellm>=1.104.0`.** It is the first release that
  picks Gemini's `thinkingLevel` for every generation after 2.x rather than
  only names containing `gemini-3`; earlier releases would send a future
  `gemini-4-*` model `thinkingBudget`, which Google's upcoming models reject
  with `400 INVALID_ARGUMENT`.
- **pydantic floor raised to `pydantic>=2.11.0`.** LiteLLM 1.104.0 already
  requires pydantic 2.11.0 or newer (2.12.0 on Python 3.14), so the old
  `>=2.8.0` could no longer be installed; the declared floor now matches the
  version that is actually installed and tested. No llmkit code changed.
- **OpenRouter: `reasoning_effort="disable"` maps to `minimal` on every Gemini
  generation after 2.x**, not only `google/gemini-3*` ids, so a future
  `google/gemini-4-*` model is not sent `none` (Gemini 3 and later cannot turn
  thinking off). The rule mirrors LiteLLM 1.104.0's.
- **Calls re-run by your own `with_retries` loop now share one `call_id`.**
  The documented wrapper pattern — `with_retries(fn, ...)` around a call made
  with `retry=NO_RETRY` — used to log every pass as a new `call_id` at
  `attempt=1`, so a refused-then-recovered call looked like two unrelated
  calls. Each pass now rejoins its logical call: the records share one
  `call_id` and `attempt` rises 1, 2, 3, exactly as when llmkit retries the
  call itself. This covers every call family, the sync bridge
  (`run_sync(with_retries(fn))`), and streams that fail after their first
  item. Calls are matched across passes by `feature`, `label` and their order
  within the pass, so two calls per pass stay two logical calls; a call made
  from another task (`create_task`, `asyncio.gather`) never joins. **If you
  count logical calls as distinct `call_id`s, those counts drop** for any code
  that wraps llmkit calls in `with_retries`: each retried pass used to count
  as its own call. Calls outside a `with_retries` loop are unchanged, and the
  record schema is unchanged.
- **The copyright holder is now Ontario Microbrewed Games, Inc.** The MIT
  licence previously named "OMGBrews", the studio's GitHub organization rather
  than its legal name. The licence terms are unchanged.

### Fixed

- **`tool_llm_call(..., output_schema=...)` re-asks a round of only malformed
  tool calls again.** Compose turns were documented to keep the tool lane's
  retry behaviour, but they charged only a malformed final answer to the
  validation budget, so a round whose every call was malformed raised
  `ToolArgumentError` on the first attempt. Compose now charges both to
  `validation_max_attempts`, as the plain tool lane does.

## [0.10.0] — 2026-08-31

### Added

- **A streaming tool turn: `tool_llm_call_stream`.** The tool lane returns a
  turn only once it is complete, which is right for a loop and wrong for a chat
  panel — assistant prose arrives in paragraph-sized blobs. This streams the
  prose and still ends at the same `ToolCallResult`, over the same
  `tools`/`tool_choice` surface as `tool_llm_call`. It is an async generator
  yielding `TextDeltaEvent | ToolCallResult`: text events as they arrive, then
  the completed turn as the **last item yielded** (an async generator cannot
  return a value, so the two shapes are distinct types and you discriminate on
  the type, not on position). `TextDeltaEvent(text)` is a new public frozen
  dataclass. Breaking out after the result is the intended stopping point and
  records as a completed call; leaving earlier records the partial transcript
  under `STREAM_ABANDONED_ERROR`. Records log under the `tools-stream` schema
  carrying `tools`, `tool_calls` and `usage`. Three deliberate differences from
  `tool_llm_call`: no `output_schema=` (compose is rejected at the signature,
  so the type checker enforces it — use the portable two-step pattern); no
  `_sync` twin (`run_sync` bridges coroutines, not async generators, as for
  `text_llm_call_stream`); and retries are transport-only, so an all-malformed
  round's `ToolArgumentError` reaches you unretried rather than being re-asked
  on `validation_max_attempts`. Unlike the plain text stream this lane requests
  token usage on the stream, so `result.usage`, the log record and the TPM
  debit stay populated — measured live on Vertex, Anthropic, OpenAI,
  OpenRouter, Google AI Studio and DeepSeek. New exports:
  `tool_llm_call_stream` and `TextDeltaEvent`.

- **A tool-calling lane: `tool_llm_call` and `tool_llm_call_sync`.** llmkit now
  owns one tool-enabled completion *turn*; the loop stays in your application,
  which is where the decision to execute a tool belongs. Describe each tool
  with `ToolDefinition(name, description, parameters)` — or
  `ToolDefinition.from_model(name, Model)` to derive the JSON Schema from a
  Pydantic model *and* get the model's arguments validated back — and steer
  selection with `tool_choice` (`"auto"`, `"none"`, `"required"`, or
  `ToolName("...")`). The turn returns a `ToolCallResult` carrying `text`, the
  narrowed `tool_calls`, `stop_reason`, and a `TokenUsage`. Each `ToolCall`
  carries the raw argument string, the parsed `arguments` dict, and `validated`
  (the Pydantic instance when the definition supplied a model). Feeding the
  next turn is two helpers: `result.to_message()` for the assistant turn, and
  `tool_result_message(call.id, output)` for each result. A malformed
  provider payload, an unknown tool name, non-JSON arguments, or arguments that
  fail the definition's model all raise `ToolArgumentError`, which names the
  tool, the call id, and the raw arguments; like a schema-validation failure it
  is re-asked within `RetryPolicy.validation_max_attempts` before it surfaces.
  The turn keeps the rest of the call
  surface's behaviour: retries, rate limiting, `feature`/`label`, `options=`,
  the per-call `provider=` override, and per-call logging under the `tools`
  log schema, whose records carry the offered `tools`, the returned
  `tool_calls`, and `usage`. New exports: `tool_llm_call`, `tool_llm_call_sync`,
  `ToolDefinition`, `ToolName`, `ToolChoice`, `ToolCall`, `ToolCallResult`,
  `TokenUsage`, `tool_result_message`, `AssistantToolMessage`,
  `ToolResultMessage`, and `ToolArgumentError`.

- **`output_schema=` on a tool call: one turn that either requests tools or
  returns a validated final answer.** The portable pattern is still two steps —
  a tool loop, then one `structured_llm_call` — and it works everywhere,
  including Gemini. On a route measured to support the combined request, passing
  `output_schema=` collapses the last turn into the loop: the call returns a
  `ToolComposeResult`, whose `parsed` is `None` on a turn that requested tools
  and your validated instance on the turn that answered. **Anthropic and OpenAI
  support it**; every other provider — and the unsafe legacy Claude models the
  Anthropic guard rejects — raises the new `ComposeUnsupportedError` *before any
  request*, with a steer to the portable pattern. It is deliberately outside
  `LLM_RECOVERABLE_ERRORS`: retrying cannot make a provider support the combined
  request. Branch on capability instead of on the exception with
  `describe_llm(config).compose_tools_schema` (from `llmkit.providers`). Compose
  turns keep the tool lane's retry, rate-limit, usage, and logging behaviour;
  their log schema is `tools+<ModelName>`. The final answer is validated
  locally and a malformed one is retried within `validation_max_attempts` —
  unlike the instructor-backed structured lane there is no repair prompt, so a
  retry re-sends the complete tool history. Gemini's own compose feature is
  preview-only, so llmkit keeps Gemini on the portable path; the
  `gemini_structured_output="json"` escape hatch is an instructor-mode setting
  and does not apply here. New exports: `ToolComposeResult` and
  `ComposeUnsupportedError`; full documentation is README's "Tool calls with a
  structured final answer".

- **`get_log_sink()` — read back the installed log sink.** `configure_llm_logging`
  had no counterpart, so a host installing a sink temporarily (a test harness, an
  eval run capturing records) had to read the private module attribute to know
  what to put back. When the logging module became a package that attribute
  moved, and every such helper silently restored logging to *off* with no error
  anywhere. `get_log_sink()` returns the installed `LogSink | None`, so the
  save/restore idiom is correct in every starting state — including logging
  deliberately disabled (`None`) and the default sink, which is a specific
  instance holding its own resolved directory rather than something
  `LocalYamlLogSink()` reconstructs. Documented in README's "Write your own
  `LogSink`".

- **A malformed tool call no longer discards the well-formed calls beside it.**
  A round's calls were narrowed in one list comprehension, so the first
  unparseable call raised out of it and took its siblings with it — nothing has
  executed at that point, which made it lossy rather than unsafe, but with
  parallel calls one bad argument string cost the whole round and a re-ask.
  Calls are now narrowed individually: the ones that parsed stay on
  `ToolCallResult.tool_calls`, and each failure is reported on the new
  `ToolCallResult.invalid_calls` as the `ToolArgumentError` it raised.
  `to_message()` is still built from `tool_calls` alone, so the assistant turn
  names only calls you can answer and the history carries no dangling
  `tool_call_id`. A round in which *every* call is malformed still raises
  `ToolArgumentError` for the whole round and is re-asked within
  `RetryPolicy.validation_max_attempts` — the retry contract is unchanged.
  Dropped calls are recorded under `invalid_calls` in the log entry's
  `response` and logged at WARNING, so a round that lost one cannot read as a
  clean round.

- **A cancelled tool round is logged as cancelled.** `asyncio.CancelledError`
  is a `BaseException`, so an interrupted round skipped the tool lane's error
  handler while its `finally` still wrote a record — leaving `error: null,
  response: null`, byte-identical to a successful round that requested nothing
  and indistinguishable from one in a consumer's eval provenance. The round now
  records `error: CancelledError` (recorded rather than skipped: it still
  consumed queue wait and provider time). The exception is re-raised untouched,
  so cancellation semantics are unchanged. An exception carrying no message now
  records its bare type name instead of a dangling `"<Type>: "`.

- **`tool_result_message(..., is_error=True)` — one convention for a tool that
  failed.** The tool-result helper was text-only, so every application invented
  its own error envelope (a JSON wrapper, a bare traceback, a sentence in the
  result) and the same model recovered differently depending on which one it
  met. `is_error` is now an optional fourth key on `ToolResultMessage`, omitted
  entirely when the result is fine — an ordinary tool-result message is
  byte-identical to before. There is no wire field to carry it (measured
  against the declared floor, litellm 1.95.0: the Anthropic translation builds
  its `tool_result` block from the id and content alone, and an
  OpenAI-compatible route would forward an unknown key to a provider that may
  reject it), so the transport renders it as the new exported
  `TOOL_ERROR_PREFIX` on the content and drops the key — one rendering,
  identical on every provider. The flag stays on the message the caller holds
  and in the `prompt` the log records. New export: `TOOL_ERROR_PREFIX`.

### Changed

- **Gemini Flash-Lite defaults now use Gemini 3.1.** Google AI Studio and
  Vertex now default to `gemini-3.1-flash-lite`; OpenRouter defaults to
  `google/gemini-3.1-flash-lite`. Vertex's default route requires the
  `global`, `us`, or `eu` multi-region endpoint, and llmkit's maintained live
  configuration now uses `us`. This replaces the Gemini 2.5 Flash-Lite default
  before Vertex retires that model on 2026-10-20.

- **The minimum `litellm` is now 1.95.0**, up from 1.87.1 (raised with the
  tool-calling lane, which needs it). If you pin llmkit's dependencies
  yourself, upgrading llmkit now pulls a transport-layer jump of eight minor
  litellm releases along with it — review litellm's own changelog across that
  range rather than treating it as a patch bump.

- **Unreleased builds now report a version of their own instead of the last
  published one.** The package version is derived from git tags: a released
  commit builds as exactly its `X.Y.Z` tag, and every commit after it builds as
  `X.Y.Z+1.devN+g<sha>`. Nothing changes for an install from PyPI. What changes
  is installing a candidate from a `git+https` pin, which previously reported
  the last published version number — so a version check against it silently
  passed, and a vulnerability scan matched it against the published release's
  advisory record rather than the code actually installed. Such a build now
  identifies the commit it came from. `llmkit.__version__` is unchanged and
  needs no attention — it already reads the installed distribution's metadata,
  so it reports the derived version automatically. `pyproject.toml` no longer
  carries a static `version` field.

- **The four largest modules are now subpackages, and the import cycle is
  gone.** `structured_output.py` (1288 lines), `rate_limiting.py` (1882),
  `json_schema.py` (1455) and `logging.py` (1006) each held several separable
  concerns behind one name, and in the rate limiter's case the layout hid one
  entirely — the circuit breaker sat between a 215-line token bucket and a
  511-line limiter class. Each is now a package of modules named for what they
  own: `llmkit/calls/` (one module per call family plus the scaffold they
  share), `llmkit/rate_limiting/` (tuning, observability, buckets, adaptive
  gates, breaker, outcome feedback, limiter), `llmkit/logging/` (record, sink,
  the shipped YAML sink, the sink registry, path safety, the dumper) and
  `llmkit/json_schema/` (the build side and the emitted model's runtime side).

  **The documented surface is unchanged**: every name in `llmkit.__all__` still
  imports from `llmkit`, and `llmkit.providers`, `llmkit.retry`,
  `llmkit.rate_limiting` and `llmkit.logging` all still work as import paths.
  What a split *does* change is deep imports of names those modules never
  promised — see **Removed** below, and read it before upgrading if you import
  anything from llmkit that is not in `llmkit.__all__`.

- **The streaming retry loop moved into `llmkit.retry`** as
  `with_retries_stream`, beside the awaitable one. `text_llm_call_stream` had
  hand-rolled its own copy of the nested-retry guard, the exhaustion log line
  and the backoff call. Retry semantics are unchanged, including the two ways
  the streaming loop deliberately differs: retry applies only before the first
  chunk, and its double-wrap warning additionally requires the failure to have
  been retryable. Its **exhaustion `ERROR` line now logs under `llmkit.retry`**
  rather than `llmkit.structured_output` — the per-attempt `WARNING`s always
  came from `llmkit.retry`, so the pair is now consistent, but a host filtering
  on the old name loses that line (the old name no longer exists as a module or
  a logger).

- **`import llmkit` no longer closes a static import cycle.** The call layer
  reaches the LiteLLM transport through `import llmkit._litellm as _litellm`
  instead of `from llmkit import _litellm`; the import stays function-local, so
  `import llmkit` still leaves litellm out of `sys.modules`, and the module
  object is still bound by attribute, so patching the transport still works.
  With the cycle gone, the package's only file-level pyright rule waiver is
  removed.

- **Two logger names moved with the code that emits on them.** The call
  surface's messages now come from `llmkit.calls` (was
  `llmkit.structured_output`, which no longer exists), and the
  provider-resolution `DEBUG` line — "Could not resolve provider for LLM log" —
  moved from `llmkit.capture` to `llmkit.calls` along with the function that
  emits it. `llmkit.logging` and `llmkit.retry` are unchanged. Splitting a
  module also changes the `module` / `filename` / `lineno` a `LogRecord`
  carries, since those come from the emitting frame rather than the logger; the
  logger *names* under `llmkit.logging` are deliberately preserved.

  One related nuance: the *non-streaming* double-wrap `RuntimeWarning` is
  reported against llmkit's own frame (it always was), and the four call
  families now reach `with_retries` through one shared helper instead of four
  separate lines. Python's default filter de-duplicates per warn-site, so a
  host that double-wraps calls of two different families now sees one warning
  where it previously saw two. The streaming warning is unaffected: it is
  reported against the *caller's* line, as before, and is now covered by a test
  that pins both the attribution and the per-call-site de-duplication.

### Removed

- **`llmkit.structured_output`.** A hard cut, not a re-export shim, matching
  the deep-import cut recorded under 0.2.0. Its nine public names all still
  import from `llmkit`; only `from llmkit.structured_output import ...` and
  `llmkit.structured_output.<name>` stop working.

- **Deep imports of names a split module never exported.** These were reachable
  only because a monolith happened to bind them at module scope; none was in
  any `__all__` or in the README. `llmkit.json_schema.JsonDict` (now
  `llmkit.json_schema.emitted.JsonDict`); `llmkit.capture.resolve_model_and_provider`
  (now `llmkit.calls._shared.resolve_model_and_provider`);
  `llmkit.rate_limiting.CircuitOpenError` and `.underlying_provider_error` (both
  still in `llmkit` / `llmkit.exceptions`); and every private name and
  incidental re-export under `llmkit.logging` — including `llmkit.logging.yaml`,
  which a test suite could reach to patch `yaml.dump`, now
  `llmkit.logging.local_yaml.yaml`.

- **`LLMCallRecord.__module__`** is now `llmkit.logging.record`, so a record
  pickled by this version cannot be unpickled by an older llmkit. Records
  pickled by older versions still load here. This only matters if you send
  records across a process boundary running a different llmkit version.

### Fixed

- `LLMCallRecord`'s docstring described 11 of its 21 fields; the tool lane's
  `tools`, `tool_calls` and `usage` had never been described anywhere, though
  the YAML body has always written them, and `prompt` — the field a sink is
  most likely to render — was never described either. All 21 are now
  documented. `llmkit._types` claimed to import nothing from `llmkit` while
  importing two TypedDicts from `llmkit.tools`; those two now live in `_types`
  and `tools` imports them back, so the claim is true and the leaf no longer
  drags pydantic into its importers. `llmkit.sync` advised callers to "prefer
  the a-prefixed async variants", which have never existed.

- **Generated `model_from_json_schema` classes pin their `__module__`.**
  `pydantic.create_model` reads it off the calling frame, and pydantic
  disambiguates two `$defs` sharing a `title` using the module path — so
  without the pin, moving the converter into a submodule would have changed the
  JSON schema sent to the provider for any schema with colliding titles. The
  emitted document is unchanged from 0.9.0.

## [0.9.0] — 2026-08-21

### Added

- **OpenRouter now translates `reasoning_effort` into its native request
  control.** A configured or per-call effort is sent as
  `reasoning: {"effort": ...}` rather than LiteLLM's flat kwarg, which avoids
  OpenRouter's local preflight rejection for Gemini 3.x. Portable `"disable"`
  becomes `"minimal"` for mandatory-thinking Gemini 3.x models and `"none"`
  elsewhere; other native values pass through unchanged. The existing
  `provider.require_parameters` preference remains in the same request body.

- **`temperature=None` requests the provider's default sampling** — the
  first way to *omit* the `temperature` field from a provider request.
  Previously every call materialized llmkit's `0.2` default, so an
  application could not follow provider guidance that says to leave
  sampling temperature unset (Gemini 3.x deprecates
  `temperature`/`top_p`/`top_k`). An explicit `None` — passed directly or
  through `LLMCallOptions` — wins the existing **config < options <
  explicit keyword** precedence and resolves to *no* `temperature` kwarg on
  the outgoing request (an identity check, so `0.0` stays a real forwarded
  value). It is accepted on every call surface: structured, plain-text,
  streaming, the sync wrappers, and the deprecated `stream_text_with_log`
  alias. The unset path is unchanged: a call that passes neither a keyword
  nor an options value still forwards `DEFAULT_TEMPERATURE` (`0.2`).
  The typed-wrapper idiom widens to `temperature: float | None | Unset =
  UNSET`.
- **`run_id`: a first-class run scope on every record and index line.**
  `call_id` joins the retry attempts of one *logical call*; nothing joined the
  calls of one **run** — an eval sweep, a rehearsal, an incident replay — so
  attributing a call to a run meant filtering `index.jsonl` by timestamp
  window, which stops discriminating the moment two runs overlap. Set a run id
  and `LLMCallRecord.run_id`, the per-call YAML body and the `index.jsonl`
  line all carry it, so one *shared* log directory stays filterable
  (`jq 'select(.run_id == "…")'`) instead of fragmenting into a directory per
  run.

  Three layers, most specific first: `llmkit.run_scope("…")` (a context
  manager), `llmkit.set_run_id("…" | None)` (process-wide), and the
  `LLMKIT_RUN_ID` environment variable, read at record-build time so a
  shell-launched process needs no code change. `llmkit.get_run_id()` reports
  what is in force. A blank environment variable counts as unset; a blank
  programmatic value raises rather than tagging every record with a value that
  groups nothing.

  Both programmatic layers exist because they fail in opposite directions:
  `run_scope` is context-scoped and crosses the `run_sync` bridge (which copies
  the caller's context onto llmkit's persistent loop) but not a
  `threading.Thread`, which starts with a fresh context; `set_run_id` is a
  process global — visible from every thread and every loop, but a single
  value. Use the global for "this process is one run", the scope for a host
  driving several at once.

  `run_id` composes with `LLMKIT_LOG_DIR` and is independent of it. With no
  scope set it is `null`, and records, YAML bodies and index lines are
  otherwise unchanged — every pre-existing index key keeps its name and
  position, so current consumers parse the new line as-is.

### Changed

- **`LLMCallRecord.temperature` is now `float | None`.** A call that
  omitted the temperature records `None` (YAML `null`), distinct from the
  `0.2` a default call records. **Source-breaking for typed custom sinks**
  that read `record.temperature` as a bare `float` — e.g. a `float` format
  spec now raises on the omitted state; handle the `None` case (see the
  README's logging section). The default YAML sink needs no change: it
  already emitted `null` for the nullable `max_tokens` / `reasoning_effort`
  fields.
- **⚠️ The log sink owns its directory's `*.yaml` and `index-*.jsonl`
  namespace — now stated in the docs.** Behaviour is unchanged; what changes is
  that it is a documented contract rather than something you find out from a
  deletion. `LocalYamlLogSink`'s retention pass is a **glob over `log_dir`**,
  not a list of files the sink remembers writing: any `*.yaml` or rotated-index
  `index-*.jsonl` file in that directory older than `retention_days` is deleted,
  whoever wrote it. Co-locating your own YAML with the per-call logs therefore
  puts it under llmkit's 30-day clock — usually what you want (a
  cross-reference file and the logs it references rot together), but it makes
  `log_dir` llmkit's directory rather than shared storage. Give llmkit a
  directory of its own (`LocalYamlLogSink(log_dir=...)` or `LLMKIT_LOG_DIR`) or
  set `retention_days=None` if you need your files to outlive the policy. The
  active `index.jsonl` is never age-pruned — only its rotated generations are.
  (Raised by PIA Maker's 0.8.0 consumer validation.)

### Notes

- **Gemini 3.x: the warning goes away, the field does not (yet).** Sending
  `temperature=None` removes LiteLLM's `DeprecationWarning` for
  `temperature`/`top_p`/`top_k` on Gemini 3.x — but with every released
  LiteLLM, `VertexGeminiConfig.map_openai_params` re-inserts
  `temperature = 1.0` (Google's recommended value) after the kwarg is
  dropped, so the deprecated field is still sent on the wire there.
  Removing that injection is an upstream LiteLLM change; until its release
  is consumed by llmkit, `temperature=None` on Gemini 3.x means "no
  warning, wire value `1.0`". The upstream contribution, floor bump, and
  transformation-level wire proof are tracked in the
  `contribute-and-consume-litellm-gemini-3-temperature-fix` task; this
  release deliberately does not claim provider-wire omission on Gemini 3.x.

## [0.8.0] — 2026-07-24

A fail-loud, own-the-decision release. Configuration that silently did nothing
now raises: unread provider knobs, a missing API key, invalid log-sink bounds,
and JSON-Schema applicators the converter used to drop. The endpoint each
request goes to is now llmkit's explicit, documented decision rather than
LiteLLM's ambient resolution chain, generated schemas survive OpenAI's strict
`response_format` validator, the sync acquire path reaches full breaker/AIMD
parity with async, and the log sink defaults to 30-day retention and private
permissions. The typed surface goes public (`Message`, `ReasoningEffort`,
`UNSET`), and the Python floor drops to 3.12.

### Added

- **`llmkit.Unset` / `llmkit.UNSET` / `llmkit.DEFAULT_TEMPERATURE` are
  public.** The not-passed sentinel that already appeared in
  `LLMCallOptions`' annotations is now a deliberate part of the typed surface
  (the openai-python `NotGiven`/`NOT_GIVEN` pattern) instead of a leaked
  private type: a caller's typed wrapper can declare `temperature: float |
  Unset = UNSET` and forward unconditionally. `repr(UNSET)` reads `UNSET`,
  and `LLMCallOptions`' repr now prints only the fields actually set —
  `LLMCallOptions(temperature=0.9)`, not six `=UNSET` entries.

- **`llmkit.Message` and `llmkit.ReasoningEffort` are public, and a prompt's
  message `content` may now be multimodal.** The call functions' `prompt`
  parameter was typed `str | list[dict[str, str]]` — the one place the
  transport's raw wire format leaked through an otherwise fully-typed surface,
  and wrong in both directions: a key typo (`{"roel": ...}`) type-checked, and
  the multimodal content-parts form LiteLLM accepts (a `content` that is a list
  of part dicts) was *rejected*. Prompts are now `str | list[Message]`, where
  `Message` is a `TypedDict` (`role: Literal["system", "user", "assistant"]`,
  `content: str | list[dict[str, object]]`): unknown keys and mistyped roles
  are type errors, and multimodal content type-checks. `reasoning_effort` is
  now the exported `ReasoningEffort` alias (`Literal["disable", "low",
  "medium", "high"] | str`) everywhere it was a bare `str`. Both types are
  exported so a caller can annotate their own prompt builders and effort
  constants. **`ReasoningEffort` is advisory, not enforcing:** under the type
  checker `Literal[...] | str` widens to `str`, so it documents the canonical
  set and drives editor autocomplete but does not statically reject a typo —
  the open `| str` arm is deliberate, since llmkit forwards the value verbatim
  to LiteLLM and providers accept values outside the set (e.g. OpenAI's
  `"minimal"`). Runtime is unchanged (a `TypedDict` is a plain dict; the alias
  is a `str`). **Compatibility note:** a caller passing a variable annotated
  `list[dict[str, str]]` as `prompt` now gets a type error — annotate it
  `list[Message]` (inline message-dict literals keep type-checking unchanged).

- **`except LLM_RECOVERABLE_ERRORS:` now actually catches a litellm-native
  503.** The litellm 503 entry in `LLM_TRANSPORT_ERRORS` matched only via a
  lazy `isinstance` hook (the metaclass stand-in that keeps `import llmkit`
  litellm-free), and Python's `except` matching bypasses such hooks — so the
  retry layer classified and retried genuine 503s correctly, but once the
  budget was exhausted the raw litellm class blew straight through the
  *documented* host degrade pattern with no warning. llmkit's transport
  boundary now re-raises every litellm-native 503 as a new llmkit-owned
  **`ServiceUnavailableError`** — a plain, statically-listed member of
  `LLM_TRANSPORT_ERRORS` (the `CircuitOpenError` / `OutputLimitError`
  precedent) — carrying `provider`, `model`, `status_code` (always 503), and
  the original `response`, with the litellm original on `__cause__`. Behaviour
  preserved by measurement: a server `Retry-After` stays readable through the
  copied `response`, and `status_code == 503` keeps the AIMD/breaker throttle
  classification intact. **Compatibility note:** code that caught
  `litellm.exceptions.ServiceUnavailableError` directly around llmkit calls
  must switch to `llmkit.ServiceUnavailableError` (or the documented
  catch-set); the raw litellm class still classifies as transport in
  `isinstance` checks, so a host's own litellm call wrapped in `with_retries`
  retries its 503s exactly as before.

- **`llmkit.__version__`.** The package now exposes its version, resolved from
  installed distribution metadata (`omg-llmkit`) so it can never drift from
  what pip installed. A source tree without dist metadata reports
  `"0.0.0+unknown"` rather than raising at import.

- **A host can pick Gemini's structured-output strategy.**
  `LLMClientConfig.gemini_structured_output` (`"schema"` | `"json"`, default
  `"schema"`) selects the instructor `Mode` for the two Gemini providers (Vertex,
  Google AI Studio) and is ignored by every other provider. `"schema"` preserves
  today's behavior exactly — Gemini's native JSON-schema constrained decoding
  (`Mode.JSON_SCHEMA`), with server-side schema enforcement. `"json"` switches to
  `Mode.JSON`: JSON-mime-type output with the schema moved into the system prompt
  and validated client-side. It exists because Gemini's constrained-decoding path
  is a measured **repetition-loop trap** — a token mask that, once the model
  starts looping, blocks exactly the tokens that would break the pattern, so the
  call spins until `max_tokens` kills it (PIA Maker measured 67-83% first-attempt
  runaway under `"schema"` vs 0% under `"json"` on real prompts, 2026-07-15).
  `"json"` trades server-side schema enforcement for an escape from that trap, at
  the cost of an occasional repair re-ask. Hosts that hit the loop no longer need
  to subclass a provider to override the private `_mode` ClassVar; the default
  changes nothing for anyone else. `make_provider(...)` accepts the same
  `gemini_structured_output` knob for the per-call `provider=` seam. An
  unrecognized value fails loudly at provider construction rather than silently
  falling back.

- **New logging surface, all additive:** `default_log_dir()` (top-level
  export) and the `LLMKIT_LOG_DIR` env override;
  `LocalYamlLogSink(retention_days=..., max_index_bytes=...)`; and three
  defaulted `LLMCallRecord` fields — `call_id`, `attempt`, `queue_wait_ms` —
  so every existing direct constructor and custom sink keeps working
  unchanged.

### Changed

- **`model_from_json_schema` rejects subschema applicators at every site, not
  only beside a `$ref`.** `allOf`, `not`, `if`, `then`, `else`,
  `dependentSchemas`, `dependentRequired`, `propertyNames`, `patternProperties`,
  `prefixItems`, `contains`, `unevaluatedProperties`, and `unevaluatedItems`
  raised beside a `$ref` but were **silently discarded** anywhere else — beside
  a plain `type`, in an array's `items`, in a `$def` body reached through a bare
  `$ref`, on the non-null branch of a nullable `anyOf`, or on the root object.
  The generated model then validated something the schema never described, in
  *both* directions: a dropped `allOf` of `minimum`/`maximum` accepted `999` for
  a `5..10` field, and a dropped `prefixItems` re-read the sibling `items` as
  "every element" instead of "every element after the prefix", so the model
  *rejected* a response the schema permits — paying for the loss in retries.
  Each now raises a `ValueError` naming the keyword and its schema path.
  `anyOf`/`oneOf` are untouched: they are the nullable spelling and still build.
  **Migration:** this is a build-time break for a schema carrying one of the 13
  keywords anywhere reachable from the root — and because llmkit's documented
  pattern is build-once-at-import, it surfaces at import/startup/test, never
  mid-traffic. Either express the constraint with a supported keyword (a plain
  `minimum`/`maximum` instead of an `allOf` of bounds) or validate it outside
  the generated model. The model it replaces was, by construction, not the model
  the schema described.

- **A config knob the selected provider does not read is now rejected, not
  silently ignored.** `LLMClientConfig` / `make_provider` accepted every
  provider-shaped field for every provider and each provider used only the ones
  it needed, dropping the rest — so a config populated generically (all fields
  filled from a settings object) *looked* like it pinned a credential or
  endpoint that was in fact ignored. `build_provider` — the single seam
  `make_provider`, `configure_llm_client`, and a direct `build_provider(config)`
  all flow through — now raises a `ValueError` naming the offending field(s) and
  what the provider does read. Each provider declares its accepted knobs
  (`_accepted_config_fields`), enforced at import. **Migration:** populate only
  the active provider's fields — an `api_key` on Bedrock/Vertex, a `base_url` on
  a fixed-endpoint provider, or a non-default `gemini_structured_output` on a
  non-Gemini provider now raises instead of being dropped. (The config docstring
  always said only the active provider's fields need be populated; this enforces
  it.)

- **Bearer providers resolve their API key explicitly: config, then the
  provider's environment variable, else raise.** The five key-authenticated
  providers (OpenRouter, Anthropic, OpenAI, DeepSeek, Google AI Studio) coerced
  a missing `api_key` to `""` and handed it to LiteLLM, which *silently* fell
  back to the ambient provider env key — an invisible identity/billing swap
  (reachable even from a stray `.env`, since importing LiteLLM runs
  `load_dotenv()`). Resolution is now explicit and documented: the configured
  key wins; else the provider's own variable (`ANTHROPIC_API_KEY`,
  `OPENAI_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`);
  else a `ValueError` at construction naming the variable. **Migration:**
  env-var-based setups keep working unchanged; a provider built with neither a
  configured key nor its env var now fails loudly at construction instead of at
  call time (or silently succeeding off an ambient key).

- **Two undocumented ways of re-pointing OpenAI, Anthropic and DeepSeek — and
  Google (AI Studio) once it has an endpoint configured — are no longer
  honoured.** Because those providers now send an explicit `api_base` (see
  **Fixed**) — and an explicit `api_base` is first in each of those four routes'
  LiteLLM endpoint chains — llmkit's value wins over a host that steered them by
  setting the `litellm.api_base` module global, or by serving one of the
  endpoint names (`OPENAI_BASE_URL`, `OPENAI_API_BASE`, `ANTHROPIC_API_BASE`,
  `ANTHROPIC_BASE_URL`, `GEMINI_API_BASE`, `DEEPSEEK_API_BASE`) from a LiteLLM
  key-management backend rather than from the process environment. Neither path
  was ever documented by llmkit, and those same six variables read from the
  **process environment still work exactly as before** — llmkit reads them
  itself now, in LiteLLM's measured precedence. Two cases stay as they were:
  Google with neither `base_url` nor `GEMINI_API_BASE` set sends no `api_base`
  at all (see **Fixed** for the measurement behind that), so both paths still
  steer it there; and Ollama's dispatch arms order their chain `litellm.api_base
  or api_base or …`, inverted relative to every other route, so the module
  global outranks the value llmkit sends. This gets a **Changed** entry
  and not only a **Fixed** one because it is *invisible at runtime*: nothing
  raises and nothing warns, the call simply goes to the public endpoint instead
  of the re-pointed one, which is precisely the failure mode a release note has
  to catch for you. **Migration:** one line — name the endpoint explicitly, with
  `LLMClientConfig(base_url=...)` or `make_provider(..., base_url=...)`.

- **`$ref` structural siblings and empty `properties` now raise in
  `model_from_json_schema`.** A structural keyword beside a `$ref` (`type`,
  `enum`, `items`, `properties`, …) that differs from the referenced schema was
  silently dropped on the annotation path — most visibly a `$ref`-sibling
  `enum`, which widened the field to an unconstrained scalar. It now raises
  unless it restates the target's value (metadata and bounds still merge,
  outer-wins). An explicit empty `{"properties": {}}` now raises like an absent
  `properties` (both would build a zero-field model that rejects every
  response), unless `additionalProperties: true` is set.

- **A negative `RetryPolicy.backoff_base_seconds` is rejected at
  construction.** `__post_init__` validated `max_attempts`,
  `validation_max_attempts`, `max_backoff_seconds`, and `retry_after_cap` but
  not the backoff base, so a negative value constructed fine and then
  *subtracted* from a server `Retry-After` — the jitter term is
  `random.uniform(0, backoff_base_seconds)`, so a negative base shortens the
  wait the provider asked for, to nothing once its magnitude reaches the
  header's value. It now raises `ValueError` alongside the other four; `0`
  stays valid as the documented way to disable computed backoff.
  **Migration:** a host building a `RetryPolicy` from a config value that can
  go negative now fails at construction instead of quietly retrying early —
  clamp the value at its source.

- **`stream_text_with_log` is renamed to `text_llm_call_stream`.** The streaming
  call function now matches the `<shape>_llm_call[_sync|_stream]` grammar the
  other call functions follow (so `grep -r llm_call` finds the whole call
  surface); its old `with_log` suffix was noise (every call function logs). The
  old name stays as a deprecated alias through the pre-1.0 window (see
  **Deprecated**). **Migration:** rename `stream_text_with_log(...)` →
  `text_llm_call_stream(...)` — identical signature and behaviour.

- **The Python floor is lowered to 3.12, and the tested-platform surface is
  widened.** `requires-python` is now `>=3.12` (was `>=3.13`): every idiom the
  library uses — PEP 695 generics, `StrEnum`, `match`/`assert_never` — is fully
  available on 3.12, so the floor now sits at the lowest version that supports
  them, verified by CI. CI runs a matrix (3.12/3.13/3.14 on Linux plus one macOS
  and one Windows cell) so the `OS Independent` classifier is actually exercised,
  not just claimed. **Migration:** none — a strict superset of previously
  supported environments.

- **AIMD saturation is judged on the provider-wide in-flight aggregate, not one
  gate's local count.** The adaptive rate limiter decides whether a 429/503/529
  should halve a provider's concurrency limit by asking "were we at the shared
  limit?" — now measured across *every* population (each per-loop async gate plus
  the sync gate) rather than the single gate the throttled call sat on. A
  self-inflicted throttle in the multi-population regime (e.g. a host's own loop
  and llmkit's persistent sync loop together over the limit) now triggers a
  decrease it previously missed. Single-population workloads are byte-identical
  and admission caps are unchanged (still per-population); multi-population
  workloads may see legitimate `"throttle"` backpressure events they never got
  before, still bounded to one halving per cooldown.

- **The public sync acquire path reaches full parity with the async path — and
  can now raise `CircuitOpenError`.** `rate_limit_acquire_sync` (and
  `GlobalRateLimiter.acquire_sync` under it) held a fixed
  `threading.Semaphore` that consulted neither the circuit breaker nor the AIMD
  limit and fed neither: an armed breaker was invisible to it, and a throttle
  it observed changed nothing. It now consults the *same* per-provider breaker
  first, before any gate — an open provider fails fast holding no slot and
  deducting no RPM token, and a HALF_OPEN probe is tracked — then acquires an
  adaptive concurrency gate whose capacity reads the **shared** per-provider
  AIMD state, so a throttle observed on either path lowers the limit the other
  honours. Two leaks close with it: a failed acquire now refunds its deducted
  RPM token, and the concurrency permit no longer leaks on a
  `KeyboardInterrupt` mid-acquire (the old `sem.acquire()` sat outside the
  `try`/`finally`, and `KeyboardInterrupt` is not an `Exception`). Parity is
  same-semantics-per-population, not one merged in-flight cap — an asyncio
  primitive cannot span loops, and threads are a third population — so
  admission caps stay per-population as before. (0.3.0 left this seam
  explicitly unchanged when the async path moved to the persistent loop.)
  **Migration:** a host calling `rate_limit_acquire_sync` with the breaker
  armed (`configure_rate_limit(breaker=True)`, still off by default) must now
  handle `CircuitOpenError`, which that seam structurally could not raise
  before.

- **A `*_sync` call made from inside a *foreign* running event loop now runs on
  the persistent loop, not a fresh one.** Such a reentrant call (an async host
  calling a `*_sync` helper) was offloaded to a one-shot worker thread with its
  own fresh loop — which under a concurrent reentrant fan-out re-created exactly
  the multi-loop regime the persistent-loop bridge exists to avoid (LiteLLM's
  process-global logging worker rebinding across short-lived loops), and quietly
  gave each such call its own loop-keyed limiter gate (async gates are keyed
  `(provider, loop)`), bypassing the per-provider concurrency cap. It is now
  submitted to the persistent loop like any other sync call: those calls share
  the per-provider cap they previously bypassed, and a `timeout` **cancels** the
  coroutine — tearing down the in-flight provider request — instead of
  abandoning the wait while a worker thread and its request run on. The calling
  thread blocks either way; that is inherent to calling sync from async. One
  reentrant case still takes a fresh loop and keeps the old semantics, including
  the documented "a timed-out worker keeps running" caveat: a coroutine running
  on the persistent loop itself calling back into sync code, where blocking that
  thread would deadlock. **Migration:** none — no signature changed; but a
  reentrant fan-out that was effectively uncapped now queues behind the
  per-provider concurrency limit.

- **⚠️ Log retention is on by default: the sink now deletes old logs.** The
  default `LocalYamlLogSink` prunes per-call YAML files older than **30 days**
  and rotates `index.jsonl` past **50 MiB** to a date-stamped generation that
  ages out under the same policy (housekeeping is hourly-throttled, on a
  worker thread, and rotation is an atomic rename that loses no lines). The
  first successful write announces the directory *and* the policy at INFO —
  before anything is ever deleted. Opt out with
  `LocalYamlLogSink(retention_days=None)` (and/or `max_index_bytes=None`) if
  your logs are an archive rather than a debugging aid. Both bounds are
  validated at construction and take a **positive** int or `None`: `0` and
  negatives raise `ValueError` rather than being read as either of their two
  plausible meanings — `retention_days=0` would put the prune cutoff at *now*,
  deleting every log on the first write (including the file that write just
  produced, whose path it returns), and `max_index_bytes=0` would rotate
  `index.jsonl` away on every housekeeping pass. The error names `None` as the
  opt-out.

- **⚠️ The default log directory moved for processes not launched from a
  project root.** It is now resolved lazily at first write — `LLMKIT_LOG_DIR`,
  else `data/llm-logs/` under the nearest ancestor with a
  `pyproject.toml`/`.git` (nearest wins; seeded with a `.gitignore` when the
  sink creates it), else a per-user state dir
  (`$XDG_STATE_HOME/llmkit/llm-logs`, `~/Library/Logs/llmkit`,
  `%LOCALAPPDATA%\llmkit\logs`) — and frozen, so a mid-run `chdir` can't split
  one process's logs. Launches from a repo root keep byte-identical paths;
  launches from a repo *subdirectory* consolidate to the repo root (previously
  they sprayed `subdir/data/llm-logs`); only processes outside any project
  move to the private state dir, announced by the first-write INFO.

- **⚠️ Log files are private by default on POSIX.** A sink-created directory
  is `0o700` and log files `0o600`. Multi-reader deployments should pre-create
  the log directory with their desired mode — the sink never re-chmods a
  directory it didn't create.

- **The per-call YAML, `index.jsonl`, and header line 2 carry three new
  fields** (`call_id`, `attempt`, `queue_wait_ms`; header line 2 gains a
  `call=<id[:8]> attempt=<n>` suffix). Header line 1 — the `head -1` triage
  shape — is byte-identical. A strict index parser must accept the three new
  keys.

- **A persistently broken sink warns once, not once per call.** The first
  failure (and any *new* failure signature — different exception type or
  errno) logs a WARNING with traceback; identical repeats drop to DEBUG. The
  latch re-arms on success and on `configure_llm_logging`.

- **⚠️ A sink misconfiguration now fails where it is made, not on every later
  call.** `configure_llm_logging` raises `TypeError` for anything that is
  neither `None` nor a `LogSink` — including the missing-parens slip of
  passing the sink *class* — instead of installing it and turning every
  subsequent call's log into a latched warning far from the mistake. The check
  is structural (a `write` method must exist; its signature is the type
  checker's job). `LocalYamlLogSink` likewise rejects a non-`Path` `log_dir`
  at construction rather than losing every log inside the write path's
  best-effort swallow. A relative log directory — explicit, via
  `LLMKIT_LOG_DIR`, or via a relative `XDG_STATE_HOME`/`LOCALAPPDATA` — is now
  made absolute when the sink freezes it, so it names one directory for the
  process's life instead of following a `chdir` and splitting the logs. And a
  third-party `write_returning_path` that breaks its `Path | None` contract is
  treated as a failed write (one latched warning, no path) rather than passed
  through, so `capture_llm_log_paths()` yields only real paths.
  **Migration:** pass an instance, not a class, and a `Path`, not a `str`. In
  tests, a bare `MagicMock()` no longer registers as a sink (structural checks
  use static attribute lookup, which `__getattr__` proxies don't satisfy) —
  use `Mock(spec=LogSink)`, a small fake class, or `configure_llm_logging(None)`.
  A relative log directory stops tracking the working directory.

### Deprecated

- **`stream_text_with_log` is a deprecated alias for `text_llm_call_stream`,
  removed in 1.0.** Calling it warns `DeprecationWarning` (eagerly, at call time)
  and otherwise behaves identically — same signature, same streamed chunks.
  Switch the call; the alias exists only to spare a hard break mid-cycle.

### Removed

- **The public `dev` extra is removed; dev tooling is now a PEP 735 dependency
  group.** The maintainer toolchain (pytest, ruff, basedpyright) no longer ships
  as a public `omg-llmkit[dev]` extra — it moved to a `[dependency-groups]` entry
  that never lands in the wheel/sdist metadata, taking it off the published
  install surface. `uv sync` installs it by default. **Migration:** `pip install
  'omg-llmkit[dev]'` no longer resolves the tooling (it warns and installs core
  only); contributors use `uv sync`.

- **The `DEFAULT_LOG_DIR` constant.** The default log directory is now resolved
  lazily at first write and frozen, rather than fixed at import time (see
  **Changed**), so no module-level constant can name it. **Migration:** use
  `default_log_dir()` (exported from `llmkit`) or pass an explicit `log_dir`.

### Fixed

- **`model_from_json_schema` models now emit OpenAI-strict-safe JSON schemas:
  no `$ref` ever carries sibling keywords, and enums inline as `Literal`.**
  Any enum property with a `description` — the single most common LLM-judge
  rubric shape — built a named `Enum` class that pydantic factored into
  `$defs`, leaving the description **beside the `$ref`**; OpenAI's strict
  `response_format` validator rejects exactly that node (`400: $ref cannot
  have keywords {'description'}`), so every OpenAI- and Azure-served model
  failed while most others accepted the same document, masking the bug
  (reported by found-in-words, whose default judge configuration —
  `openai/gpt-4o-mini` via OpenRouter — was 100% broken; measured live
  2026-07-24). A *described object-typed property* produced the identical
  illegal node through the same factoring. The fix lands at two levels.
  Enum fields are now `Literal[...]` annotations, so pydantic emits the enum
  *in place* (`{"type": ..., "enum": [...], "description": ...}` — the shape
  OpenAI's documentation shows) and the whole Enum-class apparatus
  (member-name mangling, `$defs` entries) is gone; validated instances hold
  raw scalars exactly as before (`use_enum_values=True` already guaranteed
  that, and is now inert — kept one release, then removable). Object refs
  cannot inline at the annotation level, so the generated base model now
  overrides `model_json_schema()` — the exact zero-argument call instructor
  makes — to inline any `$ref` carrying siblings at its use site (sibling
  keys win, matching the input-side outer-wins merge; pydantic <2.9's
  single-branch-`allOf` spelling of the same construct is normalised too)
  and prune `$defs` nothing references any more. Bare `$ref`s, which the
  strict validator allows, stay shared. **One deliberate strictness delta**:
  the int-based `Enum` used to coerce a numeric *string* (`"2"`) into the
  member `2`; `Literal` rejects it. Strict providers guarantee a real
  integer on the wire, so the quoted spelling only ever came from a weak
  non-strict model — which now hits instructor's validation re-ask instead
  of sliding through. Out of scope, unchanged: OpenAI strict mode also
  requires every property listed in `required`, so schemas with *optional*
  fields still need that pre-existing gap addressed separately.

- **OpenAI, Anthropic, and DeepSeek now always send an explicit `api_base`, so
  the endpoint is llmkit's documented decision.** Those three — and Google (AI
  Studio), which keeps the documented exception below — omitted `api_base`
  whenever no `base_url` was configured, which handed endpoint selection to
  LiteLLM's own resolution chain (`api_base or litellm.api_base or
  get_secret("OPENAI_BASE_URL") or get_secret("OPENAI_API_BASE") or
  "https://api.openai.com/v1"`, and the per-provider equivalents) — so a call
  carrying an *explicitly pinned* `api_key` could be routed by something llmkit
  never read. Measured on the wire against litellm 1.92.0 (2026-07-21): setting
  the `litellm.api_base` module global re-pointed OpenAI, Anthropic, and Google
  before this change, and is inert after it wherever llmkit sends an `api_base`
  (DeepSeek's route never consulted that global, so it is unchanged there). Each
  provider now resolves its endpoint through the shared `resolve_base_url`
  helper — configured `base_url`, else the provider's own environment
  variable(s) in LiteLLM's measured precedence, else llmkit's default (`None`
  for Google, see below) — and sends the result, so the destination is readable
  up front from `completion_kwargs()` instead of being inferred from a
  dependency. Resolution
  happens **there**, at the read point, and not at construction: `import llmkit`
  does not import LiteLLM (that is deferred to the first call) and importing
  LiteLLM is what runs `load_dotenv()`, so a provider built once at startup by
  `make_provider(...)` and called later still resolves against the environment
  the call actually goes out in rather than the one it was constructed in.
  **Google AI Studio is the exception and owns no default endpoint**: its base
  carries an API version LiteLLM derives *from the model* (`v1alpha` for Gemini 3
  and newer, `v1beta` otherwise), applied only when `api_base` is absent, so a
  static default would silently move some models to another version — measured,
  same run: pinning a `…/v1beta` default sent `gemini-3-pro-preview` to `/v1beta`
  where it had gone to `/v1alpha`, and pinning the bare host dropped the version
  segment entirely. Deriving the version in llmkit would be endpoint
  *computation*, the gateway-shaped work this library does not do. Google
  therefore takes a configured `base_url`, else `GEMINI_API_BASE`, else sends no
  `api_base` and lets LiteLLM pick — and in that last case alone the endpoint can
  still come from a source llmkit does not read (notably `litellm.api_base`);
  naming a `base_url` or `GEMINI_API_BASE` closes it. **The six documented
  endpoint variables are still honoured**, now read by llmkit itself:
  `OPENAI_BASE_URL` then `OPENAI_API_BASE`; `ANTHROPIC_API_BASE` then
  `ANTHROPIC_BASE_URL`; `GEMINI_API_BASE`; `DEEPSEEK_API_BASE` — hosts that steer
  their endpoint with those are unaffected. With nothing configured the outbound
  request is byte-identical to before (the defaults are LiteLLM's own, measured).
  OpenRouter and Ollama already sent `api_base` unconditionally; Bedrock and
  Vertex accept no `base_url` at all (their endpoints derive from
  `aws_region_name` / `vertex_location`). **Those two, and Google AI Studio with
  nothing configured, are now documented as the three cases where llmkit
  declines to name an endpoint it would have to compute** — including the part
  that bites: an ambient `AWS_BEDROCK_RUNTIME_ENDPOINT` or `VERTEXAI_API_BASE`
  (or, for Vertex, the `litellm.api_base` global, which outranks it) overrides
  the region you pinned, and that region is the residency control. Measured and
  written up under
  [`BEDROCK` and `VERTEX` do not own their endpoints](README.md#bedrock-and-vertex-do-not-own-their-endpoints),
  with a new offline test pinning that a configured `aws_region_name` reaches
  the endpoint the docs promise.

- **`with_retries` no longer re-asks an open circuit under its default
  `retry_on=None`.** A bare `CircuitOpenError` (raised by the opt-in circuit
  breaker) fell through the "retry on any Exception" default and was charged
  the full transport budget — violating the documented "never re-ask a circuit
  the breaker already knows is open" contract (harmless in load terms, since
  the breaker rejects each retry locally, but a contract break). It is now a
  zero-budget fail-fast signal alongside `OutputLimitError`: never retried
  under any configuration, unless a caller explicitly lists the type in
  `retry_on` (an explicit opt-in still wins). Only direct `with_retries`
  callers using the `retry_on=None` default were affected; the call functions
  (`RetryPolicy.retry_on` is never `None`) already failed fast. The wrapped
  form (`InstructorRetryException(CircuitOpenError)`) already failed fast and
  is unchanged.

- **A distinct llmkit call reached across a task boundary from inside a retry
  attempt now keeps its own retry budget.** The nested-retry guard (which
  collapses the `3 x 3 = 9` double-wrap trap to a single pass) was a bare
  context-variable flag, and context variables are copied into new tasks and
  across the sync bridge — so an `on_result` hook calling `text_llm_call_sync`,
  or a task spawned via `asyncio.create_task` from inside an attempt, silently
  lost its retries and fired a spurious `RuntimeWarning`. In the hook case that
  inherited single pass then burned the *outer* loop's budget, re-running the
  expensive main call. The guard is now keyed on the owning `asyncio` task, so
  a distinct call in its own task keeps its full budget and warns no more;
  same-task nesting (a call directly awaited inside the wrapped function) still
  collapses and warns exactly as before. **Compatibility note:** hosts that
  relied on the collapsed behaviour of such cross-task calls may now see more
  real attempts — the documented per-call retry contract restored.

- **A `$def`'s `description` now survives a nullable-wrapped or chained `$ref`.**
  `model_from_json_schema` rescued a `$ref` target's model-facing `description`
  only for a bare top-level `$ref`, so wrapping it in `anyOf`+`null` (a nullable
  field) dropped the guidance instructor sends to the model. Unifying `$ref` /
  nullable resolution into one pass carries the description through for bare,
  nullable-wrapped, and multi-hop `$ref` fields alike (nearest hop wins).

- **Explicit per-call keywords now beat `options` even at default-equal
  values.** The documented precedence (**config < options < explicit
  keyword**) detected an "explicit" keyword by comparing its value against the
  signature default, so `structured_llm_call(..., temperature=0.2,
  options=LLMCallOptions(temperature=0.9))` silently ran at `0.9`, and an
  explicit `model=None` / `retry=DEFAULT_RETRY_POLICY` could never override an
  options field. The mergeable keywords (`temperature`, `model`, `max_tokens`,
  `reasoning_effort`, `retry`, `provider`) on all five call functions now
  default to the **`UNSET`** sentinel — "was it passed" is structural, and any
  passed value (including `None`) wins, exactly as the README promises. True
  defaults are applied in one place (`resolve_call_args`); behavior without
  `options`, or with disjoint keyword/options fields, is unchanged.
  **Compatibility note:** callers passing a keyword whose value equals the old
  default *and* setting the same field on `options` previously got the options
  value; they now get their explicit keyword. Code introspecting call-function
  signatures sees `float | Unset = UNSET`-style defaults.

- **A `run_sync` caller racing `shutdown()` no longer hangs or raises.** When a
  sync call obtained the persistent event loop just as `shutdown()` tore it down,
  the submit could land on a stopped loop (the caller blocked for the full
  timeout — 600 s by default — with the coroutine leaked) or a closed one (a
  spurious `RuntimeError`). Obtaining the loop and submitting to it are now atomic
  against `shutdown()`, so a racing caller transparently retries onto a lazily
  restarted loop; a call genuinely in flight at shutdown still gets a prompt
  `asyncio.CancelledError`, no longer maskable by a secondary `RuntimeError` from
  the cancel path.

- **Structured-path transport errors are no longer double-sent inside the
  rate-limiter slot.** instructor's in-call re-ask (the loop llmkit feeds its
  `max_retries`) previously retried *every* failure except length truncation —
  so a 429/5xx/network or a permanent 401/400/403 was re-sent immediately, with
  no backoff and ignoring `Retry-After`, inside the single per-provider
  concurrency slot: one request became two, invisible to the outer retry layer.
  The in-call re-ask is now restricted to genuine parse failures (malformed
  JSON / `ValidationError`), matching instructor's own default. A transient
  error now makes **one** request per outer attempt (not two) and is retried by
  the outer layer with the full transport budget and `Retry-After` honored; a
  permanent error fails fast with no in-call duplicate. Every genuine parse
  failure still gets its one repair re-ask and is retried on the (lower)
  validation budget — this now correctly includes instructor's own
  `ResponseParsingError` (e.g. a blocked Gemini `Mode.JSON` response) and
  `AsyncValidationError` (a failing async field validator), which previously
  failed fast; length truncation still fails fast as `OutputLimitError`.

- **`base_url` now reaches the wire for Anthropic, Google AI Studio, and
  DeepSeek.** `LLMClientConfig` / `make_provider` accepted `base_url` for these
  three providers and their `build()` dropped it, so an endpoint override — a
  gateway, an audit proxy — was silently discarded and *every* request went to
  the provider's public endpoint. The docstrings' justification for that (these
  endpoints are fixed) was false: LiteLLM accepts `api_base` on the
  `anthropic/`, `gemini/`, and `deepseek/` routes. Each now forwards it as
  `api_base` on the `OpenAIProvider` pattern — only when set, so the outbound
  kwargs are byte-identical whenever `base_url` is unset. **The "only when set"
  half is superseded by a later change in this same release** — "OpenAI,
  Anthropic, and DeepSeek now always send an explicit `api_base`" above:
  Anthropic and DeepSeek forward `api_base` unconditionally now, resolved from
  the endpoint environment variables or llmkit's default, and only Google still
  omits the key when nothing is configured. What this entry fixes — a *set*
  `base_url` reaching the wire on all three — is unaffected. Bedrock and Vertex
  remain the only providers that ignore an endpoint override (theirs derives
  from region/location; neither accepts the field, so passing one there raises
  — see **Changed**). **Migration:** a host that set `base_url` on any of the
  three was talking to the public endpoint regardless and now talks to the
  configured one — confirm the value names a live, intended endpoint before
  upgrading.

- **OpenRouter's default model works again.** `OpenRouterProvider._default_model`
  was `google/gemini-2.0-flash-001`, which OpenRouter has retired — the slug is
  gone from its catalog entirely, so *every* call that relied on the default
  (i.e. constructed the provider, or set `LLMClientConfig.model = None`, without
  naming a model) failed with `NotFoundError: "No endpoints found for
  google/gemini-2.0-flash-001"`. The default is now
  `google/gemini-2.5-flash-lite` (the then-current default): the same family as the retired id, the same
  model the `GOOGLE` and `VERTEX` providers already default to, and measured
  live at 10/10 valid strict-`json_schema` structured round-trips through the
  public surface (2026-07-14). Callers who pass an explicit `model` were never
  affected.

- **Sink I/O no longer blocks the event loop.** Every log write — `mkdir`,
  the full-payload `yaml.dump`, both file writes, retention housekeeping —
  runs via `asyncio.to_thread`, for the structured, buffered-text, and
  cleanly-finished stream paths (a stream abandoned mid-flight deliberately
  writes synchronously so its truncation-witness record can't be lost while
  the generator unwinds; a write that can't be offloaded — executor already
  shut down at teardown — degrades to blocking rather than lost). The
  documented capture contracts are unchanged: the record and written path are
  captured before the call returns, and both sync-bridge teardown paths drain
  the executor so a clean exit never abandons a final write.

- **Log records from retries of one call are now joinable.** Each logical
  call mints one `call_id` (uuid4 hex) and numbers attempts 1-based across
  all three call surfaces and the sync bridge — no more joining retry records
  by feature + timestamp proximity, which broke under concurrent same-feature
  fan-out.

- **`duration_ms` no longer silently conflates limiter queue time with
  provider latency.** New `queue_wait_ms` records time queued behind llmkit's
  own rate limiter (`0.0` when disabled, `None` when the attempt failed
  before acquiring); `duration_ms` keeps its meaning, so provider latency ≈
  `duration_ms - queue_wait_ms`.

- **The live smoke suite now exercises each OpenRouter path that can rot
  independently.** It previously always overrode the model, which is why a dead
  default shipped through a green release gate. There are now two OpenRouter
  live tests: one drives the provider's *own default* with no `model=` and no
  env override (so a retired default fails the gate instead of shipping), and
  the existing one keeps pinning the strict-`json_schema` wire shape against
  `mistralai/mistral-nemo`, the model measured to echo the schema back when the
  `response_format` is sent non-strict.

### Security

- **`LLMClientConfig` no longer leaks `api_key` in its `repr`.** The frozen
  dataclass's generated repr rendered `api_key='sk-...'` verbatim, so any
  host-side `print(config)`, log line, or exception reporter's locals capture
  could exfiltrate the credential. A set key now renders as `api_key=<redacted>`
  (presence stays debuggable; the value never prints), and the repr shows only
  fields that differ from their default. **Compatibility note:** code parsing
  the repr string will see the new format.

## [0.7.0] — 2026-07-14

Structured output works again for **Anthropic, Bedrock, and OpenRouter** on a
fresh install. instructor 1.15.3 removed `Mode.ANTHROPIC_JSON` and
`Mode.OPENROUTER_STRUCTURED_OUTPUTS` from the mode registry that
`from_litellm` validates at client construction, so under the unbounded
`instructor>=1.15.1` floor every structured call through those three
providers raised `RegistryError` before any request was sent. Every mode
repin below was verified by a live structured round-trip against all eight
providers (`--run-live`, 8/8 green, 2026-07-14).

### Fixed

- **Anthropic, Bedrock, and OpenRouter all repin to `Mode.JSON_SCHEMA`**
  (from `Mode.ANTHROPIC_JSON` / `Mode.ANTHROPIC_JSON` /
  `Mode.OPENROUTER_STRUCTURED_OUTPUTS`): the strict OpenAI-style
  `response_format` json-schema, which LiteLLM translates per provider and
  OpenRouter accepts natively (its `require_parameters` routing default
  continues to keep requests on endpoints that honor it). Chosen by live
  measurement (2026-07-14, Haiku 4.5 direct and on Bedrock): `JSON_SCHEMA`
  and `MD_JSON` validate every smoke-schema field; `JSON` fails because
  Claude wraps the JSON in a markdown fence that instructor's parse path
  does not strip; `TOOLS` cannot run on a lean install (LiteLLM's tools
  branch imports its proxy machinery, which needs `fastapi`).
- **OpenRouter structured requests are strict again.** The removed
  `OPENROUTER_STRUCTURED_OUTPUTS` handler sent `"strict": true` +
  `additionalProperties: false`; instructor's core `JSON_SCHEMA` handler
  sends neither, and OpenRouter treats a non-strict json_schema as
  *advisory* — measured: `mistralai/mistral-nemo` stochastically echoing
  the schema itself. The `OpenRouterProvider` now opts into a
  `strict_json_schema` provider trait and the LiteLLM call seam upgrades
  the `response_format` to the original measured wire shape. Other
  providers' requests are byte-identical to instructor's output.

### Changed

- **`instructor` is now declared `>=1.15.4,<2`** (was `>=1.15.1` unbounded).
  The mode registry `from_litellm` construction runs against is a coupling
  surface that has already broken once inside a patch series, so the range is
  pinned to the semantics the modes are verified on. An offline, keyless test
  now constructs every shipped provider's mode against the real registry, so
  the next registry drift fails CI instead of production.

### Removed

- **The `[anthropic]` extra and the eager Anthropic-SDK construction gate.**
  With the `Mode.JSON_SCHEMA` repin no llmkit path can reach the Anthropic SDK:
  LiteLLM speaks the Anthropic HTTP API directly, and instructor >=1.15.4
  touches the SDK only inside `try/except ImportError`. `AnthropicProvider`
  and `BedrockProvider` construct without it (previously they raised
  `ModuleNotFoundError` pointing at `omg-llmkit[anthropic]`), the `[bedrock]`
  extra no longer pulls the SDK in, and `require_anthropic_sdk` is gone from
  `llmkit.providers.base`. Hosts that installed `omg-llmkit[anthropic]` can
  simply drop the extra.

## [0.6.0] — 2026-07-12

Structured calls now **fail fast on output-token-limit truncation**
(`finish_reason='length'`) instead of blindly re-asking with the same budget.

### Changed

- **A length-truncated structured completion is no longer re-asked in-call.**
  Previously instructor's in-call repair loop (two total attempts) retried a
  truncation exactly like a malformed-JSON response — but a re-ask with an
  identical token budget can only truncate again. The motivating production
  failure was a stochastic degenerate repetition loop on Gemini: once looping,
  generation only stops at the provider's output ceiling (65,535 tokens,
  multiple minutes), and the blind re-ask looped again in **6 out of 6**
  observed failures — doubling every multi-minute burn while holding a
  concurrency slot. Truncation now surfaces immediately — one generation,
  seconds — as the new `OutputLimitError`. The schema-repair re-ask for
  genuinely repairable failures (malformed JSON / `ValidationError`) is
  untouched, as is the `InstructorRetryException` wrap on exhaustion; default
  requests remain byte-identical (still no `max_tokens` key unless set).
- **The retry layer never retries an output-limit truncation, under any
  configuration.** Both budgets of `RetryPolicy` / `with_retries` treat
  `OutputLimitError` as permanent — including the `with_retries` default
  `retry_on=None` ("retry on any Exception"), which would otherwise have
  charged the new bare exception to the transport budget. An explicit
  `retry_on` that lists the type still wins (opt-in resampling).

### Added

- **`OutputLimitError`** (exported from `llmkit`), following the
  `CircuitOpenError` fail-fast-but-catchable precedent. Carries `model`,
  `max_tokens` (`None` = no cap sent, provider ceiling), and
  `completion_tokens` (best-effort from the truncated completion's usage) so
  the failure is diagnosable from the error alone: `completion_tokens` at your
  cap → raise the cap; a huge count under no cap → the prompt induces runaway
  output.
- **`LLM_OUTPUT_LIMIT_ERRORS`** subset, and `LLM_RECOVERABLE_ERRORS` is now
  the union of **four** subsets (transport + schema + backpressure +
  output-limit) — hosts that catch `LLM_RECOVERABLE_ERRORS` keep degrading
  gracefully instead of crashing on a new uncaught type. Hosts composing
  their catch-nets from the *subsets* should add `LLM_OUTPUT_LIMIT_ERRORS`
  explicitly.
- `tenacity` is now a direct dependency (already present transitively via
  instructor; the floor matches instructor's own requirement).

### Migration / risk

- **Fail-fast trades away resample luck.** A caller running a *snug*
  `max_tokens` whose healthy responses occasionally graze the cap previously
  got a silent second sample that sometimes landed under the limit; it now
  hard-fails with `OutputLimitError` instead. That is the intended trade —
  the failure becomes legible ("raise your cap") rather than silent doubled
  latency — but a borderline caller should either set caps with real headroom
  (~8× median healthy output works well in the motivating host) or opt back
  into resampling with `retry_on=(OutputLimitError, ...)`.

## [0.5.0] — 2026-06-29

### Added

- **Google Vertex AI provider (`Provider.VERTEX` / `VertexProvider`).** A second
  path to the same Gemini models the `GOOGLE` (AI Studio) provider reaches, now
  through Google Cloud — the AI Studio ↔ Vertex split mirrors the existing
  Anthropic ↔ Bedrock one. Routes `vertex_ai/<model>` and pins Gemini's native
  `Mode.JSON_SCHEMA` for structured output. Like Bedrock it carries **no bearer
  key**: Google credentials resolve from **Application Default Credentials**
  (`gcloud auth application-default login`, `GOOGLE_APPLICATION_CREDENTIALS`, or a
  workload-identity / metadata-server token), never through `LLMClientConfig`.
- **`vertex_location` data-residency selection.** `LLMClientConfig` gains
  `vertex_project` and `vertex_location` (and `make_provider` the matching
  keyword args); both are unused by every other provider. `vertex_location`
  selects the regional endpoint (`<location>-aiplatform.googleapis.com`) where the
  request is processed, so a regional value (e.g. `"europe-west4"`) pins in-region
  processing — the Vertex analog of Bedrock's `aws_region_name`. Left `None`, both
  resolve from the environment (`VERTEXAI_PROJECT` / `VERTEXAI_LOCATION`), with the
  location otherwise falling back to Google's default region. Default model is
  Gemini 2.5 Flash-Lite (parity with the AI Studio provider). Note Gemini
  availability is region-specific: a region chosen for residency may not host
  every model (incl. the flash-lite default) — an unavailable model returns a
  Vertex `400 FAILED_PRECONDITION`, so pin a `model` the region serves.
- **`omg-llmkit[vertex]` opt-in extra.** Pulls only `google-auth` (the minimal
  credential dep LiteLLM's gemini-on-Vertex path imports to mint its OAuth token —
  not the heavier `google-cloud-aiplatform`), so a non-Vertex host takes on no
  Google dependency. Constructing `VertexProvider` without it raises a clear
  `install omg-llmkit[vertex]` error eagerly at construction. Also pulled into the
  `all` extra. New public symbol: `VertexProvider` (from `llmkit.providers`).

## [0.4.0] — 2026-06-28

Adaptive backpressure: the rate limiter now reacts to provider overload instead of
offering a constant load into it. Motivated by a consumer's sustained `503`
overload window that a fixed concurrency cap plus blind retries could not ride out.

### Added

- **Adaptive per-provider concurrency (AIMD), on by default.** The per-provider
  concurrency limit now *moves*: a provider overload signal (HTTP 429 / 503 / 529)
  received while saturated halves the limit (floored at 1, at most one decrease per
  refractory window so a correlated burst is a single step), and it recovers toward
  `max_concurrent` on a wall-clock interval once the provider stops pushing back. It
  only ever lowers the limit *below* `max_concurrent`, never above — so a provider
  that never throttles behaves identically to the previous fixed cap. Turn it off
  with `configure_rate_limit(adaptive=False)`. The throttle signal is read from the
  *unwrapped* provider error, so structured calls (where the error arrives wrapped
  in `InstructorRetryException`) drive it too. `configure_rate_limit` gains an
  `adaptive=` parameter and `RateLimitConfig` an `adaptive` field.
- **Per-provider circuit breaker, opt-in (off by default).** Arm it with
  `configure_rate_limit(breaker=True)`. Once a provider's throttle rate over a
  rolling window (the last 20 real outcomes, ≥ 50% throttled) trips it, the limiter
  **fails fast** for that provider — raising `CircuitOpenError` immediately, holding
  no concurrency slot and deducting no RPM token — for a 30s cooldown, after which a
  single probe tests recovery (a clean success closes it, any failure re-opens). It
  reads the *same* unwrapped per-provider outcome stream as adaptive concurrency, and
  is the "limit is effectively 0 while the provider is down" case that AIMD's
  floor-of-1 cannot express. **Off by default** because, unlike adaptive concurrency
  (which only ever *reduces* load), it flips "eventually succeeds" → "fails fast" — the
  host opts in. `CircuitOpenError` is a new fail-fast exception carrying `.provider`;
  it joins `LLM_RECOVERABLE_ERRORS` (via a new `LLM_BACKPRESSURE_ERRORS` subset) so a
  host's existing degrade-on-503 `except` keeps catching it, but it is **never
  retried** by the library. `BackpressureEvent.reason` widens with `"breaker_open"` /
  `"breaker_half_open"` / `"breaker_closed"`. New public symbols: `CircuitOpenError`,
  `LLM_BACKPRESSURE_ERRORS`; `configure_rate_limit` gains a `breaker=` parameter and
  `RateLimitConfig` a `breaker` field.
- **Backpressure observability.** `backpressure_callback(cb)` installs a callback
  (a context var, like `retry_progress_callback`, so it crosses the `run_sync`
  boundary) that receives a `BackpressureEvent(provider, old_limit, new_limit,
  reason)` on every adaptive limit change (and, when the breaker is armed, every
  breaker transition). New public symbols: `backpressure_callback`,
  `BackpressureCallback`, `BackpressureEvent`.
- **`Retry-After` is honoured.** When a retried provider error carries a
  `Retry-After` (a `retry-after` / `retry-after-ms` header, an HTTP-date, or the
  SDK's numeric attribute), the backoff waits that duration instead of the computed
  exponential — capped at the new `RetryPolicy.retry_after_cap` field (default 60s)
  so a hostile value can't wedge a call, read from the unwrapped error so structured
  calls honour it, and honoured even when `backoff_base_seconds` is 0. Absent a
  header, backoff is byte-identical to before. Applies to both `with_retries` and the
  streaming retry loop.

### Changed

- The per-provider concurrency primitive is now a **FIFO** gate (replacing the
  `asyncio.Semaphore`): waiters are admitted in strict arrival order, so a newcomer
  can no longer barge ahead of an older waiter under sustained saturation.
- The opt-in **RPM token-bucket** now admits its waiters in **FIFO** order too, on
  both the async and sync paths. Previously a waiter slept on a computed delay and
  then re-contended, so a newcomer could take the freshly refilled request token an
  older waiter was about to claim — leaving an individual waiter's latency unbounded
  under sustained self-saturation. The async path serializes waiters on a
  per-event-loop lock held across the refill wait; the sync path on a one-shot-ticket
  queue with no event loop. The aggregate rate is unchanged (only *who* is admitted
  next is ordered). The **TPM** gate is fair by construction — it deducts nothing at
  admission, so it cannot barge — and is left as the plain wait-for-budget loop.
- A call **cancelled mid-acquire** (after its RPM token is deducted but before it
  holds a concurrency slot — e.g. a `run_sync` timeout) now **refunds** the RPM
  token, so a systematically-cancelled workload no longer silently shrinks its own
  effective RPM.

No breaking changes: `adaptive` defaults on but can only reduce load below the
existing cap; the circuit breaker defaults **off** (a host arms it explicitly);
`RateLimitConfig` / `configure_rate_limit` gain trailing optional fields/parameters;
`RetryPolicy` gains a trailing field; `LLM_RECOVERABLE_ERRORS` keeps catching exactly
what it did plus the new fail-fast `CircuitOpenError` (which only ever arises once a
host opts into the breaker).

## [0.3.0] — 2026-06-15

### Changed

- **Synchronous calls now run on one persistent event loop.** `run_sync` — and
  the `structured_llm_call_sync` / `text_llm_call_sync` wrappers built on it —
  previously drove each call on a *fresh event loop per call*. Under a concurrent
  sync fan-out (many threads each making one sync call) those short-lived loops
  raced LiteLLM's process-global logging worker, flooding stderr and occasionally
  stalling an otherwise-successful call for up to LiteLLM's ~600 s request
  timeout. Every sync call now runs on a single, lazily-started, process-global
  loop on a dedicated daemon thread, so LiteLLM's logging worker binds once and is
  drained once — at interpreter exit, via `atexit`. A call made from *inside* an
  already-running event loop still falls back to a one-shot worker thread with its
  own loop. On the persistent-loop path a `timeout` now also **cancels** the
  coroutine on the loop (tearing down the in-flight provider request) instead of
  leaking it. **No public API changed.** Internally, the per-calling-thread
  concurrency `threading.Semaphore` the `*_sync` wrappers used is gone: the
  per-provider concurrency cap is now enforced inside the async path by the shared
  loop's semaphore, so a cross-thread sync fan-out is still bounded by it. The
  hand-rolled public sync acquire path (`rate_limit_acquire_sync`) is unchanged.

## [0.2.0] — 2026-06-09

Everything accumulated since `0.1.2` in one MINOR release: it carries
default-behavior changes and a small breaking surface. (The `0.1.3`/`0.1.4`
numbers were bumped internally but never published; their work ships here.)

**Migrating from 0.1.2.** Most code keeps working unchanged, but four changes
flip a default, change a contract, or move a symbol — review these first:

- **Transient-error retries are on by default.** Every call function now retries
  the recoverable set on its own. If you already wrap calls in your own retry
  loop, pass `retry=NO_RETRY` (or wrap with `with_retries`, which auto-collapses
  the inner pass) to avoid multiplied budgets. Permanent 4xx (401/400/403) fail
  fast and are never retried.
- **Per-provider concurrency limiting is on by default** (cap **8** concurrent
  calls per provider). Lower it with `configure_rate_limit(max_concurrent=...)`,
  or `enabled=False` to turn it off. RPM/TPM remain opt-in (off unless set), so
  an unset request is byte-identical to before — note a migrator's old
  per-minute tuning stays inert until you set `rpm=`/`tpm=`.
- **The `LogSink` protocol changed** (breaking for custom sinks): `write(record)`
  now returns `None`, not `Path | None`. A third-party sink must drop the
  return; path tracking moved to `capture_llm_log_paths()` and
  `LocalYamlLogSink.write_returning_path()` (see _Removed_).
- **A few symbols moved or were removed** (all breaking — see _Removed_):
  `get_provider`/`get_llm_config` → `build_provider`/`describe_llm`;
  `with_retries(max_retries=...)` → `max_attempts=...`; the `*Provider` classes,
  `with_retries`, and `GlobalRateLimiter` are no longer re-exported from the
  package root (import them from `llmkit.providers` / `llmkit.retry` /
  `llmkit.rate_limiting`); `capture_llm_log_paths` / `capture_llm_records` moved
  from `llmkit.structured_output` to the new `llmkit.capture` module (the
  top-level `from llmkit import ...` is unchanged). The Anthropic SDK is now the
  opt-in `omg-llmkit[anthropic]` extra — install it (or `[bedrock]` / `[all]`)
  only if you route Anthropic or Bedrock.

### Added

- `RetryPolicy.max_backoff_seconds` (default `30.0`) — a ceiling on any single
  backoff sleep. Previously the full-jitter ceiling `base * 2**(attempt-1)`
  was uncapped, so a large `max_attempts` could sleep hours on late attempts.
  The cap propagates through the call functions and `with_retries`.
- `text_llm_call_sync(...)` — a synchronous wrapper around `text_llm_call`,
  matching the existing structured sync wrappers and removing the call-surface
  asymmetry for non-streaming LLM calls.
- `model_from_json_schema(schema, *, name=None)` — converts a **JSON-schema
  dict** into a Pydantic model class at runtime, so consumers who declare their
  structured-output contracts as JSON-schema dicts (shared across Node /
  frontend / Python) no longer hand-write a converter before calling
  `structured_llm_call`. The intended pattern is **build-once-reuse**
  (`Invoice = model_from_json_schema(schema)` at import, then pass `Invoice` as
  `output_schema` on every call); `structured_llm_call`'s signature is
  unchanged (still `output_schema: type[T] -> T`, no `dict` overload). Built on
  `pydantic.create_model` (no new third-party dependency). Supported subset:
  `object` with `properties` and a `required` array; scalars (`string` /
  `integer` / `number` / `boolean`, plus `null` / nullable via
  `["string", "null"]` or an `anyOf` null branch); `array` with `items`
  (including arrays of objects); `enum` (string or integer members); nested
  objects inline or via local `$ref` (`#/$defs/...` / `#/definitions/...`); and
  `additionalProperties` as `true` / `false` / absent (a *typed*
  `additionalProperties` map is rejected). Anything outside the subset raises a
  clear `ValueError` naming the construct and its path, rather than silently
  producing a wrong model. Two footguns the CaCL dogfood hit are handled and
  tested: (1) a non-required field maps to an *optional* Pydantic field
  defaulting to `None`, and the generated model's `model_dump` /
  `model_dump_json` drop a `None` left in an **optional** field by default, so
  an omitted optional is **absent** rather than `"field": null` (which would
  fail downstream re-validation against the same schema) while an
  explicitly-null *required* nullable field is kept; pass `exclude_none=False`
  to keep every null, or `exclude_none=True` to drop them all. (2) A title-less
  or empty-titled schema still yields a validly-named class (default
  `JsonSchemaModel`), which `create_model` and `instructor` both require.
  Generated models default to `extra="forbid"`, so a response carrying a key
  not in the schema is rejected rather than silently kept (a hallucinated extra
  field fails loudly — stricter than JSON Schema's permissive
  `additionalProperties` default); `"additionalProperties": true` opts an
  object into `extra="allow"`, and an explicit `"type": "object"` with no
  `properties` raises (set `"additionalProperties": true` for an intentionally
  free-form object) instead of silently building a zero-field strict model that
  rejects every real response. Per-field bounds outside the supported set are
  dropped, and a constraint that doesn't match the field's type, or a mixed
  string/integer `enum`, is handled safely (see _Fixed_). Exported from the
  package root.
- A `py.typed` marker so consumers' type checkers honor llmkit's type hints
  (the package is basedpyright-clean and already declares the `Typing :: Typed`
  classifier, but without the PEP 561 marker downstream tools treated it as
  untyped and required an `ignore_missing_imports` override).
- **Opt-in per-provider requests-per-minute (RPM) and tokens-per-minute (TPM)
  rate limiting**, alongside the existing concurrency cap. `configure_rate_limit`
  gains `rpm=` / `tpm=` arguments (both `None` / off by default), and
  `RateLimitConfig` / `get_rate_limit_config()` now report them. RPM and TPM are
  **opt-in** — unlike concurrency, there is no universally sane per-minute
  default (it's your account's metered limit), so leaving them unset sends a
  request **byte-identical** to the prior behaviour. Each is a per-provider
  **token bucket** with a deliberately *small* burst depth — `min(max_concurrent,
  rpm)` requests for RPM, roughly one second of tokens for TPM, **not** a full
  minute's quota — so a cold or idle bucket admits a fan-out-sized burst and
  then smooths to the sustained rate without ever emitting ~2× the published
  per-minute limit inside one provider-side window; TPM is debited by each
  call's measured
  `usage.total_tokens` (a streamed call usually reports no usage and so does not
  debit TPM, consistent with cost being `None` for streams). This addresses the
  CaCL dogfood gap where a migrator's old `rate_limit_rpm` went inert under the
  concurrency-only model — the binding limit on a metered account is usually
  RPM/TPM, not concurrency, and the concurrency cap does not stand in for an RPM
  limit. The acquire context managers (`rate_limit_acquire_async` /
  `rate_limit_acquire_sync`, and `GlobalRateLimiter.acquire_async` /
  `acquire_sync`) now yield a `RateLimitSlot` whose `record_tokens(...)` debits
  the TPM budget; a host joining the limit by hand calls it once it knows a
  call's usage. `RateLimitSlot` is exported from the package root. Per-credential
  scoping for multi-tenant hosts remains a deliberate non-goal (llmkit is
  single-tenant by design; see `docs/planning/opinions.md` §6.4).
- `get_rate_limit_config()` (returning a frozen `RateLimitConfig`) — the
  symmetric read for `configure_rate_limit`, so a host can log or assert its
  effective `enabled` / `max_concurrent` / `rpm` / `tpm` at startup without
  reaching into limiter internals. Both are exported from the package root.
- **AWS Bedrock** provider (`Provider.BEDROCK` / `BedrockProvider`, `bedrock/`
  LiteLLM prefix), giving first-class access to Claude-on-Bedrock. Unlike every
  other provider, Bedrock authenticates through the standard **AWS credential
  chain** rather than a bearer `api_key`: the new optional
  `LLMClientConfig.aws_region_name` carries only the region (the single
  AWS-shaped field; unused by all other providers), while secrets resolve from
  the ambient chain (environment / shared config / instance role) and never
  pass through the config. Structured output is pinned to
  `instructor.Mode.ANTHROPIC_JSON` — the same Claude-native mode the direct
  Anthropic provider uses (the model is Claude). `Mode.BEDROCK_JSON` is
  deliberately avoided: it targets instructor's `from_bedrock` (boto3) client
  and drops `model` when driven through `from_litellm`, this library's call
  seam. `reasoning_effort` is forwarded where the underlying model supports it. The
  default model is Claude Haiku 4.5 via its **cross-region inference profile**
  id (`us.anthropic.claude-haiku-4-5-20251001-v1:0`) — current Claude models on
  Bedrock are typically reached through inference profiles rather than plain
  on-demand ids; pass a different profile-, partition-, or on-demand-prefixed id
  as `model` to route elsewhere. `boto3` (for SigV4 signing) ships via the opt-in
  `omg-llmkit[bedrock]` extra, so non-Bedrock installs gain no AWS dependency.
  `BedrockProvider` is exported from the package root.
- Direct **DeepSeek** provider (`Provider.DEEPSEEK` / `DeepSeekProvider`,
  `deepseek/` LiteLLM prefix), giving first-class access to `deepseek-chat` (V3)
  and `deepseek-reasoner` (R1) on a first-party key rather than the indirect
  `openrouter/deepseek/...` hop (which adds a gateway markup). Structured output
  is pinned to DeepSeek's native JSON mode (`instructor.Mode.JSON`); the strict
  `Mode.JSON_SCHEMA` the other direct providers use is rejected by DeepSeek's
  API, while `Mode.JSON` is measured to validate on both models (live smoke
  test). `reasoning_effort` is forwarded for `deepseek-reasoner` and is harmless
  on `deepseek-chat`. `DeepSeekProvider` is exported from the package root.
- Direct **OpenAI** provider (`Provider.OPENAI` / `OpenAIProvider`, `openai/`
  LiteLLM prefix), giving first-class access to GPT / o-series / GPT-5 models
  without the indirect `openrouter/openai/...` hop (which adds a markup and a
  different structured-output mode). Structured output is pinned to OpenAI's
  native structured-outputs mode (`instructor.Mode.JSON_SCHEMA`), and
  `reasoning_effort`
  is forwarded for reasoning models on the same seam as the other providers. An
  optional `base_url` points the provider at OpenAI-compatible gateways; left
  unset, LiteLLM uses OpenAI's default endpoint. `OpenAIProvider` is exported
  from the package root.
- The retry helpers `retry_progress_callback` and `RetryProgressCallback` are
  now exported from the package root, so callers no longer reach into
  `llmkit.retry` directly. (`with_retries` is **not** part of the headline
  surface — it stays importable from `llmkit.retry`; see _Removed_ below.)
- `RetryPolicy` (plus `DEFAULT_RETRY_POLICY` and `NO_RETRY`) is exported from
  the package root — the per-call knob for the now default-on transient-error
  retry layer (see _Changed_ below). `RetryPolicy` is a frozen dataclass
  (`max_attempts`, `backoff_base_seconds`, `retry_on`); pass `retry=NO_RETRY`
  to opt a call out, or a custom instance to tune the budget.
- Reasoning/thinking control via `LLMClientConfig.reasoning_effort` (and a
  per-call `reasoning_effort` override on `structured_llm_call` /
  `structured_llm_call_sync` / `text_llm_call`), forwarded to LiteLLM. Lets
  callers disable Gemini thinking (`reasoning_effort="disable"`) so it
  doesn't consume the `max_tokens` budget and truncate structured output.
  Set once on the config and every call inherits it; the per-call value
  overrides it. Backward-compatible; defaults to provider behaviour — when
  unset (`None`) no `reasoning_effort` kwarg is sent, so the outbound
  request is byte-identical to before. `LLMCallRecord` also records the
  per-call setting for log completeness.
- `make_provider(provider, *, api_key=None, model=None, base_url=None,
  reasoning_effort=None, aws_region_name=None)` — build a provider from raw
  credentials in one line for the per-call `provider=` override, without an
  `LLMClientConfig`. Exported from the package root.
- `build_provider(config)` as the canonical construct-from-config function
  (replaces `get_provider`). Exported from the package root.
- `describe_llm(config)` as the read-snapshot accessor (replaces
  `get_llm_config`), importable from `llmkit.providers`.
- `model_from_json_schema` now carries per-field JSON-schema constraints into
  the generated Pydantic model: numeric `minimum`/`maximum`/`exclusiveMinimum`/
  `exclusiveMaximum` map to `ge`/`le`/`gt`/`lt`, and `minLength`/`maxLength`
  plus `minItems`/`maxItems` map to `min_length`/`max_length`, so generated
  models validate value bounds, not just shape. Bounds are resolved through
  `$ref` chains of any depth and through nullable wrappers; exclusive bounds
  are recognised in their numeric (Draft 2020-12) form only — the Draft-4 /
  OpenAPI-3.0 boolean form (`"exclusiveMinimum": true` beside a `"minimum"`) is
  dropped, leaving the sibling *inclusive* bound; constraints outside the
  supported set (e.g. `pattern`, `format`, `multipleOf`) remain silently
  dropped with no partial enforcement, and per-field `description` passthrough
  is unchanged.
- `capture_llm_records()` context manager — captures the per-call
  `LLMCallRecord` objects (approximate cost, resolved model/provider, duration,
  error) for calls in its scope, with no custom sink, across both the async
  call functions and the `run_sync` sync bridge. Exported from the package
  root.
- `LLMCallOptions`, an opt-in **frozen** bundle of the per-call keyword
  arguments (`temperature` / `model` / `max_tokens` / `reasoning_effort` /
  `retry` / `provider`) accepted as `options=` on `structured_llm_call`,
  `structured_llm_call_sync`, `text_llm_call`, `text_llm_call_sync`, and
  `stream_text_with_log`, to cut the repeated per-call keyword block; the
  flat-keyword path is unchanged. Precedence is config < `options` < explicit
  per-call keyword. `feature` is intentionally **not** part of `LLMCallOptions`
  — it stays a required per-call keyword as a deliberate telemetry forcing
  function. Exported from the package root.
- `rate_limit_acquire_async(provider_key)` and
  `rate_limit_acquire_sync(provider_key)` context managers in
  `llmkit.rate_limiting` — the public way to join the global per-provider rate
  limit by hand (e.g. from a LangChain chat-model wrapper) without referencing
  `GlobalRateLimiter`. Each yields a `RateLimitSlot` whose `record_tokens(...)`
  debits the TPM budget when configured.
- An `on_result` semantic-validation **re-roll hook** on the call functions
  (`structured_llm_call` / `_sync`, `text_llm_call` / `_sync`) plus a new
  exported `ResultValidationError`. The callback is invoked
  with each attempt's result; raising `ResultValidationError` from it rejects a
  result that *parsed* but is *semantically* wrong (an empty register, an
  unresolved citation, a total that doesn't reconcile) and re-rolls the call.
  The re-roll is charged against the **validation budget**
  (`RetryPolicy.validation_max_attempts`, default 2) — the same budget a schema
  failure uses, so a deterministically-bad result can't burn the full transport
  budget; on exhaustion the last `ResultValidationError` propagates, and each
  attempt (rejected ones included) is its own logged call. Folds an
  LLM-then-validate-then-re-roll loop consumers hand-rolled into the call
  itself. `text_llm_call`'s hook receives the response text. Like
  `feature`, `on_result` is a per-call keyword, not part of `LLMCallOptions`.
- An `omg_llmkit` **import shim**: the distribution installs as `omg-llmkit` but
  imports as `llmkit`, and a mistaken `import omg_llmkit` (e.g. a post-install
  smoke test using the install name) now raises a clear one-line redirect to
  `import llmkit` instead of a bare `ModuleNotFoundError`.

### Changed

- **The Anthropic SDK moved from a core dependency to the opt-in
  `omg-llmkit[anthropic]` extra.** It was core through 0.1.2 on the belief that
  `instructor` forced it at import; measured against `instructor>=1.15.1`, that
  is false — `instructor` reaches the SDK only at *call time*, on its
  `ANTHROPIC_*` usage-accounting path (`from anthropic.types import Usage` inside
  `instructor/core/retry.py`, guarded by the mode), so plain `import llmkit` and
  a Google-only flow never touch it. Non-Anthropic hosts now take on no Anthropic
  dependency. The `AnthropicProvider` and `BedrockProvider` (both pin
  `ANTHROPIC_JSON`, so both need the SDK at call time) raise a clear
  `install omg-llmkit[anthropic]` error *at construction* when the SDK is absent,
  rather than failing cryptically on the first completion. The `[bedrock]` extra
  pulls in `[anthropic]` (it routes Claude), and a new convenience `[all]` extra
  installs every provider's optional dependencies at once. **Migration:** hosts
  that route Anthropic or Bedrock should install `omg-llmkit[anthropic]` (or
  `omg-llmkit[bedrock]`, or `omg-llmkit[all]`); hosts on other providers need no
  change.
- **Transient-error retries are now on by default.** `structured_llm_call`,
  `structured_llm_call_sync`, `text_llm_call`, `text_llm_call_sync`, and
  `stream_text_with_log` retry
  the curated recoverable set (429 / 503 / 5xx, timeouts, transient
  provider errors) on their own — with full-jitter backoff — so
  reliability no longer depends on every caller wrapping each call. The transient
  set names the specific transient `openai` subclasses (`RateLimitError` /
  `InternalServerError` / `APIConnectionError`) rather than their broad
  `openai.APIError` base, so **permanent 4xx errors — authentication (401),
  bad-request (400), permission (403) — fail fast** instead of burning the retry
  budget. Programming errors (e.g. `TypeError`) still propagate immediately. The budget is the new
  per-call `retry: RetryPolicy` argument: pass `retry=NO_RETRY` to opt out or a
  custom `RetryPolicy` to tune it. This layer stays **separate** from
  instructor's in-call schema-repair budget (instructor's `max_retries`, which
  llmkit pins to `2` — two in-call attempts, i.e. one repair re-ask) —
  no double-counting — and each attempt remains its own logged call (so
  `capture_llm_log_paths` sees one path per attempt). Streaming retries only a
  failure that occurs **before the first chunk** is yielded; a partially
  consumed stream cannot be transparently restarted. `with_retries()` remains
  exported as the explicit, composable path for wrapping any awaitable, and now
  takes a `retry_on` filter.
- **Transport and schema-validation retries now have separate budgets.** The
  recoverable set is split into `LLM_TRANSPORT_ERRORS` (rate limits, transient
  5xx, network/timeout) and `LLM_SCHEMA_ERRORS` (pydantic `ValidationError`,
  instructor `InstructorRetryException`), and `RetryPolicy` counts each against
  its own budget: transport keeps `max_attempts` (default **3**), while the new
  `validation_max_attempts` (default **2** = one retry) governs schema failures.
  A deterministically-wrong schema or impossible constraint can no longer burn
  the full transport budget on doomed re-asks, while a *transiently*-malformed
  JSON response still earns one cross-call retry. `LLM_RECOVERABLE_ERRORS`
  remains the **union** of the two subsets, so its documented `except`-clause
  catch-set contract is unchanged. `NO_RETRY` disables **both** budgets (a single
  attempt). `RetryPolicy` gains `validation_max_attempts` and
  `validation_retry_on` (defaulting to `LLM_SCHEMA_ERRORS`); this cross-call
  layer remains separate from instructor's in-call repair (instructor's
  `max_retries`, pinned to `2` — one repair re-ask that fixes malformed JSON
  *within* one attempt before any `ValidationError` reaches the retry layer).
  Flagged by the PIA Maker and FiW dogfoods of the 0.2.0 RC.
- **Unified the public retry attempt-count on `max_attempts`.** `RetryPolicy`
  already used `max_attempts`; `with_retries(...)` now uses it too, with the same
  semantics everywhere — *total attempts including the first* (`N`, not `1 + N`).
  The old `with_retries(..., max_retries=...)` keyword and the progress-callback
  `max_retries` keyword were **removed outright** (hard cut, no shim — see
  _Removed_ below); both now use `max_attempts`. `LLM_TRANSPORT_ERRORS` and
  `LLM_SCHEMA_ERRORS` are exported from the package root alongside
  `LLM_RECOVERABLE_ERRORS`.
- **`with_retries` now guards against nested retry-budget multiplication.**
  Because the call functions retry internally by default, wrapping one in
  `with_retries` previously multiplied the budgets silently (the `3 × 3 = 9`
  trap the PIA Maker dogfood hit). `with_retries` now detects (via a context
  variable) when it runs *inside* an already-active llmkit retry loop and
  collapses that inner layer to a **single pass** — so the budgets no longer
  multiply, and per-attempt logging is preserved. An *accidental* double-wrap
  additionally emits a filterable `RuntimeWarning` (so consumers running under
  `-W error` can filter it). The guard does not affect `with_retries` wrapping a
  plain (non-llmkit) awaitable, which still retries normally. The clean way to
  drive retries from an outer wrapper is to opt the inner call out with
  `retry=NO_RETRY` — which collapses the inner pass **without** warning; this is
  documented in `with_retries`' docstring.
- **Concurrency rate limiting is now on by default, scoped per provider.**
  Previously the limiter was off until a host opted in, and a single process-wide
  budget fronted every provider. It is now active out of the box and bounds
  concurrent calls **per provider** (keyed by the effective provider name, the
  same value logging records), so fan-out to one provider can't overrun its rate
  limits or eat another provider's budget. The default cap is **8 concurrent
  calls per provider** — headroom for the fan-out workloads consumers actually
  run, while still bounding a self-inflicted burst; a tightly-metered account can
  lower it. `configure_rate_limit(max_concurrent=..., enabled=...)` changes the
  cap or turns it off, and `get_rate_limit_config()` reads back the effective
  values.
- The internal LiteLLM call layer now forwards a provider's **full**
  `completion_kwargs()` dict (splatting it into the call) instead of
  cherry-picking `api_key` / `api_base`. This lets a provider carry whatever
  credential kwargs LiteLLM needs — e.g. Bedrock's `aws_region_name` — without
  the shared call layer growing per-provider knowledge. No change for the
  existing providers (their kwarg dicts are unchanged); the request shape is
  byte-identical for `api_key` / `api_base` providers.
- Provider dispatch (`build_provider`, the renamed `get_provider` — see
  _Removed_) now **fails loud** on an unknown provider instead of silently
  constructing an `OllamaProvider`. The previous `else` catch-all meant a
  newly-added `Provider` enum member routed to a confusing local-Ollama failure;
  dispatch is now an exhaustive `match` whose fall-through calls
  `typing.assert_never`, so an unwired member is caught statically by
  basedpyright, raises `AssertionError` at runtime, and fails a dedicated
  exhaustiveness test. No behaviour change for the existing providers.
- The provider layer is reorganized from a single `providers.py` module into a
  `llmkit.providers` **package** with one module per provider over a
  provider-agnostic `base` module, so adding a provider is a self-contained new
  file plus one wiring line. The reorganization itself is purely internal —
  `Provider`, `LLMClientConfig`, and the `*Provider` classes keep importing from
  `llmkit.providers` — though this release *separately* renames
  `get_provider`/`get_llm_config` and trims the root re-exports (see _Removed_).
- `LLMClientConfig.model` is now optional (`str | None`, default `None`); a
  falsy model resolves to the selected provider's own default model instead of
  producing a broken `"<prefix>/"` LiteLLM id.
- Reserved `get_*` for reads and `build_*` / `make_*` for construction:
  `build_provider` replaces `get_provider`, and `describe_llm` replaces
  `get_llm_config`. (Both old names are removed from the public surface — see
  _Removed_ below.)
- The `LogSink` protocol method is now `write(record) -> None` (was
  `-> Path | None`); the file detail no longer leaks into the shared contract.
  `LocalYamlLogSink` exposes its written path via a new `write_returning_path()`
  method, and `capture_llm_log_paths()` continues to work unchanged.
- Documented the dual-homed `model` / `reasoning_effort` precedence explicitly
  — config < `options` < explicit per-call keyword — across the call-function
  docstrings and README, and documented `feature` as a deliberate required
  telemetry forcing function (intentionally excluded from `LLMCallOptions`).
- **OpenRouter now requests schema-honoring routing by default.**
  `OpenRouterProvider` sets OpenRouter's `provider.require_parameters` routing
  preference (via `extra_body`), so a structured-output request only lands on a
  serving endpoint that honors the strict `response_format` — closing the sharp
  edge where OpenRouter advertises `structured_outputs` at the *model* level but
  a routed *serving* endpoint silently ignores the schema and returns free-form
  JSON (a confusing downstream validation failure). It restricts routing to
  capable endpoints, which can in principle reduce availability or shift cost;
  construct `OpenRouterProvider(..., require_parameters=False)` to opt out. The
  `LLMProviderInterface.completion_kwargs` return type widened from
  `dict[str, str]` to `dict[str, object]` to carry the nested routing
  preference alongside the string credential kwargs.
- Documented that a **fully per-call host needs no global config source**: a
  caller that passes `provider=` on every call can run without
  `configure_llm_client(...)` — the call runs on the per-call provider alone and
  logging records it as the effective provider. Also flagged the
  `temperature=0.2` default and the per-call `provider=` override prominently in
  the README (onboarding papercuts from the greenfield integration).
- **`import llmkit` no longer imports LiteLLM eagerly**, roughly halving import
  time (measured ~5.3s → ~2.4s in a CI-like environment); LiteLLM loads on the
  first call. The one observable seam: the litellm-native 503 entry in
  `LLM_TRANSPORT_ERRORS` (`litellm.exceptions.ServiceUnavailableError`) is now
  a lazy stand-in resolved at `isinstance` time — classification behaves
  identically once litellm is loaded, but a bare `except LLM_TRANSPORT_ERRORS:`
  / `except LLM_RECOVERABLE_ERRORS:` clause cannot catch that one
  litellm-native class (Python's `except` matching bypasses the lazy check).
  Every other member still catches as usual, an openai-SDK 503 arrives as
  `openai.InternalServerError` and matches, and `isinstance` checks — what the
  retry layer uses — are unaffected.
- **The sync bridge's default `timeout` is now 600 seconds** (was 60), and
  `run_sync` accepts `timeout=None` for unbounded. The budget governs a
  `*_sync` call made from inside a running event loop (the worker-thread path);
  60s was shorter than a routine slow completion plus on-by-default retries,
  so the old default could abandon a healthy call. The same release also makes
  the timeout actually fire at the deadline (see _Fixed_).
- `structured_llm_call` / `structured_llm_call_sync` now bound their output
  type parameter to Pydantic (`[T: BaseModel]`). With the new `py.typed`
  marker, passing a dataclass or plain class as `output_schema` is a *type
  error* in your checker instead of a runtime failure inside instructor.
  Non-breaking for every valid caller.
- Dependency floors raised to the effective minimums the resolver already
  forced in practice: `openai>=2.20.0`, `pydantic>=2.8.0`, `httpx>=0.28.0` —
  lower-bound resolution (e.g. `uv --resolution lowest`) now succeeds instead
  of reporting no solution. Package metadata also moved to a PEP 639 SPDX
  license expression (`License-Expression: MIT`, with the LICENSE file still
  shipped).

### Removed

- **Breaking:** `with_retries` no longer accepts the deprecated `max_retries`
  keyword (hard-cut, no shim) — use `max_attempts` (same meaning: total attempts
  including the first). Passing `max_retries` now raises `TypeError`. The
  retry-progress callback keyword was likewise renamed `max_retries` ->
  `max_attempts` (the `RetryProgressCallback` protocol and the
  `handle_retry_failure` invocation), so callbacks now receive `max_attempts`.
- **Breaking:** `get_provider` and `get_llm_config` are removed from the public
  surface; use `build_provider` and `describe_llm` (importable from
  `llmkit.providers`) respectively.
- **Breaking:** `GlobalRateLimiter` removed from `llmkit.__all__` (still
  importable from `llmkit.rate_limiting` for internal use); replace
  `GlobalRateLimiter.acquire_async` / `acquire_sync` with `rate_limit_acquire_async`
  / `rate_limit_acquire_sync`, and `GlobalRateLimiter.is_enabled()` with
  `get_rate_limit_config().enabled`.
- **Breaking:** third-party `LogSink` implementations must drop the
  `Path | None` return from `write` and return `None`. The shipped
  `LocalYamlLogSink` is updated; consumers tracking file paths use
  `capture_llm_log_paths()` or `LocalYamlLogSink.write_returning_path()`.
- **Breaking:** `capture_llm_log_paths` (and the new `capture_llm_records`) no
  longer live in `llmkit.structured_output` — the capture seam moved to the new
  `llmkit.capture` module, so the 0.1.x deep import
  `from llmkit.structured_output import capture_llm_log_paths` now raises
  `ImportError`. Import from `llmkit.capture`, or use the unchanged top-level
  `from llmkit import capture_llm_log_paths, capture_llm_records`. (Relatedly,
  the new `LLMCallOptions` is defined in `llmkit.options`; the top-level
  `from llmkit import LLMCallOptions` is the supported path.)
- **Headline-surface trim (Breaking for `from llmkit import` of these names).**
  The seven concrete `*Provider` classes
  (`OpenRouterProvider` / `OllamaProvider` / `GoogleProvider` /
  `AnthropicProvider` / `OpenAIProvider` / `DeepSeekProvider` /
  `BedrockProvider`), `LLMInfo`, `describe_llm`, `with_retries`, and
  `GlobalRateLimiter` are demoted out of `llmkit.__all__`. They remain
  importable from their submodules (`llmkit.providers`, `llmkit.retry`,
  `llmkit.rate_limiting`); only the top-level re-export is gone.

### Fixed

- **Logging is now best-effort against *any* exception, not an enumerated
  set.** The YAML sink's handlers caught only `(OSError, yaml.YAMLError,
  UnicodeError)`, so an exotic failure (e.g. `RecursionError` from a cyclic
  structure) escaped a sink documented as never breaking the call, and the
  truncated exclusive-create file was left orphaned. The sink and the
  `index.jsonl` append now swallow any `Exception` (warning with context), the
  orphan is unlinked on any post-create failure, and an index-line failure no
  longer discards the already-written YAML path. Sanitized `feature`/`label`
  filename components are also clamped to 80 UTF-8 bytes, so a long label can
  no longer make every log write fail with `ENAMETOOLONG`.
- **`LocalYamlLogSink` is hardened against collisions, path traversal, and
  header forgery.** Per-call YAML filenames now carry a `uuid4` suffix and are
  opened with exclusive-create, so two concurrent calls with the same
  timestamp/feature/label can no longer share a path or silently truncate each
  other's log — note this changes the **filename format**, so tooling that
  globs or parses log filenames should expect the extra suffix. `feature` and
  `label` are sanitized before they reach the filesystem (separators and
  control characters stripped, `.` runs collapsed), so a value like
  `"../escape"` can no longer write outside `log_dir`. And the values
  interpolated into the `#` verdict header are flattened to one line, so an
  embedded newline cannot forge a second verdict line and corrupt `head -1`
  triage.
- **A failed `text_llm_call` attempt logs `response: null`, not `""`.** The
  empty-string initializer made a pre-content failure indistinguishable from a
  successful empty completion; the record now matches the documented
  "accumulated text, or None" contract (streaming keeps its intentional
  partial-transcript-on-error behavior).
- **A raising custom serializer can no longer mask a structured call's
  result.** The `model_dump()` on the logging path ran unprotected in the
  `finally`; a schema with a raising `@model_serializer` would replace the
  successful return value (or the real provider error) with the serializer
  exception. The dump now degrades the *logged* response to `None` with a
  warning.
- **Ctrl-C abandons an in-flight sync call instead of resuming it during
  teardown.** After `KeyboardInterrupt` stopped the loop mid-call, the
  logging-drain `finally` restarted the loop and resumed the interrupted call
  for up to the full drain timeout, then discarded its result. The bridge now
  cancels and settles the pending main task before draining, without masking
  the caller's `KeyboardInterrupt`.
- **`with_retries(retry_on=None)` routes wrapped transport causes to the
  transport budget.** With the documented "retry on any Exception" default, an
  `InstructorRetryException` wrapping a 429/503 was charged to the *lower*
  validation budget — the exact misclassification `underlying_provider_error`
  exists to prevent. The unwrapped cause is now classified against
  `LLM_TRANSPORT_ERRORS` when `retry_on` is unset.
- **Rate-limit provider keys are case-insensitive.** The limiter keyed budgets
  by exact string, but llmkit's own calls use display names (`"OpenAI"`) while
  the public helpers' examples said `"openai"` — a host following the docs
  silently acquired against a separate budget. Keys are now casefolded at the
  acquire boundary, so any casing joins the same rpm/tpm/concurrency budget;
  examples updated to the canonical names.

- **A real provider 503 is retried again.** LiteLLM maps HTTP 503 to its own
  `ServiceUnavailableError`, which subclasses `openai.APIStatusError` directly —
  not `openai.InternalServerError` — so the canonical transient "model
  overloaded" error matched neither retry budget and propagated unretried.
  `litellm.exceptions.ServiceUnavailableError` is now listed explicitly in
  `LLM_TRANSPORT_ERRORS`.
- **`stream_text_with_log` now participates in the nested-retry guard.** Its
  hand-rolled retry loop ignored the `_retry_active` flag that `with_retries`
  documents (and the other call functions honor), so wrapping stream consumption
  in `with_retries` could multiply pre-first-chunk attempts up to
  `max_attempts × max_attempts` with no warning. The stream loop now collapses
  to a single pass under an outer llmkit retry loop (with the same
  `RuntimeWarning`) and arms the guard around its own attempts.
- **A stream abandoned by its consumer is no longer logged as a clean `ok`
  call.** Breaking out of (or closing) `stream_text_with_log`, or cancelling
  the consuming task, produced a log record indistinguishable from a successful
  call carrying a partial transcript. The record now keeps the partial
  transcript but carries the error marker
  `llmkit.STREAM_ABANDONED_ERROR` ("Abandoned: stream closed
  by consumer before completion"), so the YAML verdict header reads `# ERROR`;
  `GeneratorExit` / `CancelledError` are always re-raised, never swallowed, and
  the abandoned-stream record is written deterministically at close time rather
  than whenever garbage collection finalizes the generator.
- **Structured calls get the documented single in-call schema repair.**
  instructor turns an integer `max_retries` into `stop_after_attempt(n)` — *n
  attempts total* — so the previous `max_retries=1` meant zero repair re-asks
  and every validation failure burned a full cross-call attempt (new request,
  log record, rate-limit slot). Now `max_retries=2`: two in-call attempts, one
  repair.
- **`LocalYamlLogSink` no longer drops `max_tokens` and `reasoning_effort`.**
  `LLMCallRecord` carried both fields but the YAML body never serialized them,
  so file-sink users couldn't tell from a log whether a truncated response was
  cap-limited or thinking was disabled. Both now appear in the per-call YAML
  (the compact `index.jsonl` deliberately omits them).
- **Per-call YAML logs are now always `yaml.safe_load`-able.** The sink dumped
  with the default (unsafe) Dumper, so a response containing an `Enum`,
  `Decimal`, or `set` was written as `!!python/object` tags — unparseable by
  `safe_load` and an arbitrary-code-execution hazard under full `yaml.load`.
  The sink now uses a `SafeDumper` subclass that renders enums as their values
  and any other non-plain object as a string.
- **`configure_rate_limit(max_concurrent=0)` now raises instead of hanging
  every call forever.** `Semaphore(0)` is a legal, permanently-locked
  semaphore, so a zero cap was accepted at configure time and every subsequent
  call blocked with nothing pointing at the misconfiguration; negative values
  raised only at the first call. `configure` now validates `max_concurrent < 1`
  with a `ValueError`, symmetric with the rpm/tpm checks.
- **`model_from_json_schema` rejects typeless non-object roots with a clear
  error.** A root carrying `enum`/`anyOf`/`oneOf` (or nothing recognizable as
  an object) without `"type": "object"` previously fell through to the object
  builder and silently produced a zero-field, `extra="forbid"` model that
  rejected every real response.
- **`model_from_json_schema` rejects a propertyless `{"type": "object"}` with
  a clear error.** An explicit object — root or nested — with no `properties`
  key likewise built a zero-field strict model that rejected every real
  response; it now raises a `ValueError` naming the path and suggesting
  `"additionalProperties": true` for an intentionally free-form object (which
  builds an open `extra="allow"` model).
- **`model_from_json_schema` validates the `required` array instead of
  silently mis-building.** A non-list `required` (or a non-string entry) was
  silently ignored — making *every* field optional — and a `required` name
  with no matching property built a model that was wrong in both directions.
  Both now raise a clear `ValueError` naming the offending value.
- **`model_from_json_schema` enforces constraints on array items.** Bounds on
  an array's `items` schema (`minLength`, `minimum`, …) — keywords in the
  documented supported set — were silently dropped, so schema-violating
  elements validated. Item constraints now wrap the element annotation,
  composing with nullable, enum, and `$ref` items.
- **`model_from_json_schema` honors constraint keywords that are siblings of a
  `$ref`.** Resolution replaced the schema dict outright, so
  `{"$ref": ..., "minimum": 5}` lost the bound (while a sibling `description`
  was honored). Sibling keywords now merge over the resolved target with
  outer-wins precedence, matching Draft 2020-12 and the module's existing
  merge behavior.
- **`model_from_json_schema` resolves `$ref` chains of arbitrary depth.** Field
  type resolution unwrapped at most two `$ref` hops, so a three-or-more-hop
  chain (`A → B → C → scalar`) fell through to the self-contradictory
  `no 'type', 'enum', or '$ref' — got keys ['$ref']` error. Resolution now
  loops; a cycle made purely of `$ref`s fails with the same clear
  recursive-schema error that object-level recursion already raised.
- **`model_from_json_schema` rejects the property names pydantic genuinely
  cannot carry — and only those — with a clear error.** A property with a
  leading underscore (like `_id`, silently dropped as a private attribute) or
  in pydantic's `model_*` protected namespace (`model_config` → `TypeError`,
  `model_dump` → a leaked protected-namespace error) crashed or corrupted deep
  inside `create_model`; such names now fail with the module's standard
  `ValueError` naming the property and its path. Names that merely shadow
  pydantic's *deprecated v1 shims* (`schema`, `json`, `dict`, `copy`,
  `validate`, `construct`, `parse_obj`, …) work fine as fields, so they build
  working fields — without pydantic's shadows-an-attribute warning spam.
- **`model_from_json_schema` rejects a non-dict `anyOf`/`oneOf` branch with a
  clear error.** A branch list like `["string", {"type": "null"}]` raised an
  opaque `AttributeError` (calling `.get` on the `str`); it now fails with a
  `ValueError` naming the keyword and field path.
- **Transient transport failures in a *structured* call now get the full
  transport retry budget.** instructor wraps every exhausted attempt —
  including a 429/503/network failure — in `InstructorRetryException`, which is
  in `LLM_SCHEMA_ERRORS`, so a wrapped transport error was charged the lower
  `validation_max_attempts` budget (2) instead of `max_attempts` (3) — strictly
  fewer retries than the identical error gets on the plain-text path. The retry
  layer now unwraps `InstructorRetryException` to its underlying provider error
  (`underlying_provider_error`) and routes a transport cause to the transport
  budget; a genuine schema failure still uses the validation budget.
- **A *permanent* 4xx inside a structured call now fails fast, as documented.**
  The same instructor wrapping caught a 401/400/403 too, and because the
  wrapper is in `LLM_SCHEMA_ERRORS`, a structured call with (say) a bad API key
  was *retried* on the validation budget — four provider requests plus a
  backoff sleep before the caller saw the error, while the plain-text path
  failed after one. A wrapped cause that is neither transport- nor
  schema-shaped now re-raises immediately — exactly one attempt — matching the
  fail-fast contract; an explicit `retry_on` that lists the wrapper type still
  retries, preserving caller intent.
- **The per-provider concurrency cap now binds the sync wrappers across
  threads.** Each `*_sync` call runs on a fresh event loop whose per-`(provider,
  loop)` asyncio semaphore was always uncontended, so a thread-pool fan-out of
  `structured_llm_call_sync` / `text_llm_call_sync` was effectively unlimited.
  The sync wrappers now hold a loop-agnostic per-provider `threading.Semaphore`
  in the calling thread around the whole bridged call, so cross-thread sync
  fan-out shares one cap. One honest caveat (documented in
  `llmkit.rate_limiting`): async callers on a shared loop and sync callers in
  other threads are capped on independent semaphores, so a workload mixing both
  can momentarily hold up to 2 × `max_concurrent` in-flight calls per provider;
  RPM/TPM budgets are shared across both populations.
- **The on-by-default concurrency limiter no longer raises "bound to a different
  event loop" across sync calls.** The per-provider async semaphore was cached
  in a process-global registry keyed by provider name alone, but an
  `asyncio.Semaphore` binds to the event loop it first *blocks* on. Because the
  sync bridge (`*_llm_call_sync`) runs a fresh loop per call, a saturated
  provider on one call's loop would hand its now-bound semaphore to the next
  call's loop and raise `RuntimeError` the moment it had to block. The registry
  is now keyed per `(provider, loop)` and prunes closed loops, so a contended
  cap survives the loop change. (Only surfaced under genuine contention, which
  is why it escaped the earlier per-group review.)
- **`capture_llm_records()` / `capture_llm_log_paths()` now capture across a
  `*_sync` call made from inside a running event loop.** On that path `run_sync`
  offloads to a worker thread, and a bare `executor.submit` does not propagate
  `contextvars`, so the capture buffer (held in a `ContextVar`) was invisible to
  the worker and the call's record was silently dropped. The worker now runs
  inside a copy of the caller's context, so capture (and the retry progress
  callback) cross the boundary as documented.
- **`model_from_json_schema` no longer crashes at validation time on a
  constraint keyword that doesn't match the field's type.** A length bound on a
  numeric field (or a numeric bound on a string field) was passed straight to
  pydantic's `Field`, which accepts it at build time but raises `TypeError` on
  the first validation — turning a stray keyword in an otherwise-valid schema
  into an opaque crash on the first response. Such a mismatched constraint is
  now dropped (gated by the field's resolved JSON type), honoring the
  drop-the-unsupported contract instead of crashing.
- **`model_from_json_schema` now rejects a mixed string/integer `enum` with a
  clear error** naming the construct and its path, instead of silently building
  a model that coerces members to one base and then rejects its own
  schema-valid values (e.g. integer `1` stored — and required — as `"1"`). The
  supported subset is a homogeneous string *or* integer enum.
- **`model_from_json_schema` no longer crashes on signed / colliding integer
  enums, and enum fields now dump as raw scalars.** A non-contiguous integer
  enum such as `[-1, 1, 2, 3, 4, 5]` (FiW's eval-judge schema, where `-1` is an
  "Unknown" sentinel) raised `ValueError: _sunder_ names ... are reserved`: the
  member-name builder stripped the sign, so `-1` and `1` collided on key `"1"`
  and the collision suffix bumped one to the reserved `_1_`. Member names are
  now letter-led and sign-preserving (`NEG_1`, `N_1`), so they can never form a
  reserved `_sunder_`/`__dunder__` name. Generated models also set
  `use_enum_values=True`, so a validated instance stores the raw scalar —
  `model_dump()` yields `2`, not `<Enum._2: 2>` (so a dict consumer that
  `model_dump()`s the result gets raw values). Surfaced by the FiW
  0.2.0 RC dogfood.
- **Synchronous calls no longer leak a `coroutine 'Logging.async_success_handler'
  was never awaited` `RuntimeWarning` to stderr.** LiteLLM logs successes
  asynchronously without awaiting inline — it queues the
  `async_success_handler` coroutine on a background worker — so the sync bridge
  (`structured_llm_call_sync` and the sync text path, via `run_sync`) could
  close its event loop with that coroutine still un-awaited, surfacing the
  warning on an otherwise clean call (flagged by the FiW dogfood of the 0.2.0 RC
  in both a CLI and a Lambda). `run_sync` now **drains** LiteLLM's pending async
  logging before tearing the loop down: it flushes the logging worker's queue
  (awaiting the queued handlers) and then cancels any remaining background tasks
  — bounded by the same `timeout` budget so a hung callback can't wedge the
  bridge, and applied to **both** `run_sync` branches (the `asyncio.run` path
  and the worker-thread path used when a loop is already running). The drain is
  best-effort and never converts a successful call into a failure; genuine call
  errors still propagate.
- `text_llm_call` now coerces provider **list-content** responses to a single
  string. Some providers return `message.content` as a list of content blocks
  rather than a string; the call previously returned that list verbatim,
  violating its `str` return annotation (and the README's documented coercion).
  Text blocks are now joined and non-text blocks skipped, so the return value
  is always a string.
- The Anthropic provider raised `ModuleNotFoundError: No module named
  'anthropic'` on the first call, because the SDK `instructor` requires for
  `ANTHROPIC_JSON` usage accounting was never declared as a dependency. A clean
  `pip install omg-llmkit` can now call the Anthropic provider out of the box.
- **A `*_sync` call made from inside a running event loop now honors its
  `timeout`.** On that path `run_sync` drove the worker through a
  `with ThreadPoolExecutor(...)` block whose `__exit__` calls
  `shutdown(wait=True)`, so a timed-out `future.result(timeout=...)` could not
  return until the in-flight provider request finished — the `timeout` argument
  was effectively inert in the documented async-framework case, contradicting
  the docstring. The executor is now torn down with `wait=False`, so a
  `TimeoutError` reaches the caller at the deadline while the abandoned worker
  drains in the background (one leaked non-daemon thread + request until they
  finish on their own, as the docstring already warned).
- **A streaming text call no longer dies with `IndexError` on an empty-`choices`
  chunk.** `_chunk_delta_text` indexed `chunk.choices[0]` unconditionally, but
  LiteLLM preserves an explicitly empty `choices=[]` — which the first-class
  Gemini provider emits for metadata-only / keepalive frames. The error is not
  in the retry set and, once any content has been yielded, was re-raised
  unretried, killing the stream mid-flight and discarding partial output. Such a
  frame is now skipped (treated as an empty delta).
- **A non-streaming text completion no longer crashes with `IndexError` on an
  empty-`choices` response.** `acompletion_text` read `response.choices[0]`
  before the `None` → `""` coercion, so a degenerate `{"choices": []}` body
  (e.g. from a malformed OpenAI-compatible proxy) raised instead of degrading to
  an empty string. The index is now guarded.
- **Per-call YAML logs are written as UTF-8.** The per-call log file was opened
  with `open(candidate, "x")` (platform-default encoding) while the dump emits
  raw non-ASCII (`allow_unicode=True`), so on a non-UTF-8 host any call
  containing emoji/accents/CJK raised `UnicodeEncodeError` — which, subclassing
  `ValueError`, escaped both the `OSError`/`YAMLError` handlers, bypassing
  orphan cleanup and the index write. The file is now opened with
  `encoding="utf-8"` (matching the index writer) and the handlers also catch
  `UnicodeError` so any residual encode failure still cleans up and degrades.
- **`model_from_json_schema`'s default dump no longer drops an explicitly-null
  *required* field.** The generated model's `model_dump`/`model_dump_json`
  excluded *every* `None` to keep an unset optional from round-tripping as
  `"field": null` — but that also dropped a field in the schema's `required`
  array that is legitimately nullable (`["string", "null"]` or an `anyOf` null
  branch) and set to `None`, so `model(a=None).model_dump()` returned `{}` and
  then failed re-validation with `'a' is a required property` — the exact
  footgun the exclusion exists to prevent, inverted. The drop is now scoped to
  optional fields; a required null is kept. `exclude_none=False` (keep every
  null) and `exclude_none=True` (drop every null) remain available explicitly.
- **`model_from_json_schema` accepts the canonical nullable-enum spelling.** A
  nullable enum's standard JSON Schema form carries `null` as an enum member
  (`{"type": ["string", "null"], "enum": ["a", null]}`) — JSON Schema requires
  it there for an actual `null` to validate — but the enum builder rejected any
  non-`str`/`int` member, so it failed with `Unsupported enum value None` while
  accepting the looser null-free spelling. The `null` member is now dropped once
  the field has resolved as nullable (its nullability rides the `X | None`
  union), for both the `type`-list and `anyOf`/`oneOf` shapes. A `null` member
  on a *non-nullable* field still fails loud (a type that forbids `null` but an
  enum that permits it is contradictory), as does an enum whose only member is
  `null` — with an error naming the actual defect (a nullable enum needs at
  least one non-null member), not a misleading "'enum' must be a non-empty
  list".

## [0.1.2] — 2026-06-05

### Added

- `max_tokens` parameter on `structured_llm_call` /
  `structured_llm_call_sync`, forwarded to the provider (parity with
  `text_llm_call`). Backward-compatible; defaults to no cap. When unset
  (`None`) the outbound request is byte-identical to before — no
  `max_tokens` key is sent. `LLMCallRecord` also records the cap for log
  completeness.

## [0.1.1] — 2026-06-05

### Added

- Per-call `provider` override on `structured_llm_call`,
  `structured_llm_call_sync`, `text_llm_call`, and `stream_text_with_log`.
  Passing an explicit `LLMProviderInterface` (e.g. an `OpenRouterProvider`
  built from credentials) routes that single call through a different
  provider family without changing the app-wide `configure_llm_client`
  registration; `None` (the default) preserves the existing behaviour, so
  every current caller is unchanged. The invocation log records the
  provider that actually ran.

## [0.1.0] — 2026-06-05

Initial public release.

### Added

- Provider-agnostic call surface over LiteLLM (with `instructor` for structured
  output) across OpenRouter, Google, Anthropic, and local Ollama.
- `structured_llm_call` / `structured_llm_call_sync` — validated Pydantic output,
  with each provider pinned to its native JSON-schema mode (never auto-`Mode.TOOLS`).
- `text_llm_call` and `stream_text_with_log` for plain-text and streamed calls.
- Process-global async rate limiter (`GlobalRateLimiter`, `configure_rate_limit`).
- Transient-error retries (`with_retries`, `LLM_RECOVERABLE_ERRORS`), kept
  separate from instructor's schema-repair retries.
- Agent-readable logging: `LocalYamlLogSink` writes verdict-first per-call YAML
  plus an append-only `index.jsonl`; pluggable `LogSink` protocol for custom sinks.
- Approximate per-call cost (`approximate_cost`) sourced from LiteLLM's response
  estimate, for budget visibility.

[Unreleased]: https://github.com/OMGBrews/llmkit/compare/v0.13.0...main
[0.13.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.13.0
[0.12.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.12.0
[0.11.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.11.0
[0.10.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.10.0
[0.9.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.9.0
[0.8.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.8.0
[0.7.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.7.0
[0.6.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.6.0
[0.5.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.5.0
[0.4.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.4.0
[0.3.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.3.0
[0.2.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.2.0
[0.1.2]: https://github.com/OMGBrews/llmkit/releases/tag/v0.1.2
[0.1.1]: https://github.com/OMGBrews/llmkit/releases/tag/v0.1.1
[0.1.0]: https://github.com/OMGBrews/llmkit/releases/tag/v0.1.0
