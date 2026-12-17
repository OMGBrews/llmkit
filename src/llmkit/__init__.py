"""LLM client with multi-provider support.

Provides a thin, opinionated layer over **LiteLLM** (with ``instructor`` for structured output)
that gives the application a unified, provider- agnostic call surface across cloud providers
(OpenRouter, Google AI Studio, Gemini Enterprise Agent Platform (formerly Vertex AI), Anthropic,
OpenAI, DeepSeek, AWS Bedrock, Cerebras, Moonshot, Alibaba) and local Ollama.

This package provides:
- The structured / plain-text / tool-calling call functions, buffered and
  streamed, and a decision call that answers closed questions with
  probabilities (Google AI Studio only)
- Provider switching based on a host-supplied config
- A process-global async rate limiter shared across all calls
- Default-on transient-error retries with full-jitter backoff (RetryPolicy)
- Per-call invocation logging via a pluggable sink (with approximate cost)
- An opt-in, host-pluggable response cache, with in-process coalescing of
  identical buffered requests
- Run scoping, so every record and index line is filterable by run id

The headline surface below is what a typical consumer needs. Lower-level
symbols stay importable from their submodules (``llmkit.providers``,
``llmkit.retry``, ``llmkit.rate_limiting``) without crowding the top level:
the concrete ``*Provider`` classes, ``describe_llm`` / ``LLMInfo``,
``with_retries``, and ``GlobalRateLimiter`` all live there.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

from llmkit._diagnostics import DiagnosticLoss, DiagnosticsHealth, get_diagnostics_health
from llmkit._types import (
    TOOL_ERROR_PREFIX,
    AssistantToolMessage,
    ChatMessage,
    Message,
    ReasoningEffort,
    ServiceTier,
    ToolResultMessage,
)
from llmkit.cache import (
    InMemoryLLMCache,
    LLMCache,
    LLMCacheEntry,
    configure_llm_cache,
    get_llm_cache,
    llm_cache_key,
)
from llmkit.calls import (
    STREAM_ABANDONED_ERROR,
    decision_llm_call,
    decision_llm_call_sync,
    structured_llm_call,
    structured_llm_call_sync,
    text_llm_call,
    text_llm_call_stream,
    text_llm_call_stream_sync,
    text_llm_call_sync,
    tool_llm_call,
    tool_llm_call_stream,
    tool_llm_call_stream_sync,
    tool_llm_call_sync,
)
from llmkit.capture import (
    capture_llm_log_paths,
    capture_llm_records,
)
from llmkit.decisions import (
    ChoiceAnswer,
    ChoiceOption,
    ChoiceProbability,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionQuestion,
    DecisionRefusedError,
    DecisionResult,
    PredicateAnswer,
    PredicateQuestion,
    ScoreAnswer,
    ScoreLevel,
    ScoreProbability,
    ScoreQuestion,
)
from llmkit.exceptions import (
    LLM_BACKPRESSURE_ERRORS,
    LLM_CONTENT_FILTER_ERRORS,
    LLM_OUTPUT_LIMIT_ERRORS,
    LLM_RECOVERABLE_ERRORS,
    LLM_SCHEMA_ERRORS,
    LLM_TOOL_ERRORS,
    LLM_TRANSPORT_ERRORS,
    CircuitOpenError,
    ComposeUnsupportedError,
    ContentFilterError,
    DecisionRouteUnsupportedError,
    FinishReasonError,
    LLMClientNotConfiguredError,
    LlmkitError,
    OutputLimitDiagnostics,
    OutputLimitError,
    ProviderFailureError,
    ReasoningEffortUnsupportedError,
    ResultValidationError,
    SchemaEngineError,
    ServiceTierUnsupportedError,
    ServiceUnavailableError,
    StructuredOutputError,
    ToolArgumentError,
    ToolChoiceUnsupportedError,
    TransientProviderError,
    UnsupportedSchemaError,
)
from llmkit.json_schema import model_from_json_schema
from llmkit.logging import (
    LLMCallRecord,
    LocalYamlLogSink,
    LoggingFailure,
    LoggingHealth,
    LogSink,
    OutcomeErrorItem,
    RequestOutcome,
    RequestSnapshot,
    configure_llm_logging,
    default_log_dir,
    get_log_sink,
    get_logging_health,
)
from llmkit.logging._delivery import (
    flush_llm_logs,
    flush_llm_logs_async,
)
from llmkit.logging._policy import LogDeliveryPolicy
from llmkit.options import (
    DEFAULT_SCHEMA_REPAIRS,
    DEFAULT_TEMPERATURE,
    UNSET,
    LLMCallOptions,
    Unset,
)
from llmkit.providers import (
    LLMClientConfig,
    LLMProviderInterface,
    Provider,
    build_provider,
    configure_llm_client,
    make_provider,
)
from llmkit.rate_limiting import (
    DEFAULT_RATE_LIMIT_POLICY,
    BackpressureCallback,
    BackpressureEvent,
    RateLimitConfig,
    RateLimitPolicy,
    RateLimitSlot,
    backpressure_callback,
    configure_rate_limit,
    get_rate_limit_config,
    get_rate_limit_policy,
    rate_limit_acquire_async,
    rate_limit_acquire_sync,
)
from llmkit.retry import (
    DEFAULT_RETRY_POLICY,
    NO_RETRY,
    RetryPolicy,
    RetryProgressCallback,
    retry_progress_callback,
)
from llmkit.run_scope import (
    RUN_ID_ENV_VAR,
    get_run_id,
    run_scope,
    set_run_id,
)
from llmkit.tools import (
    TextDeltaEvent,
    TokenUsage,
    ToolCall,
    ToolCallResult,
    ToolChoice,
    ToolComposeResult,
    ToolDefinition,
    ToolName,
    tool_result_message,
)

# Distribution version, resolved from installed metadata rather than hardcoded
# so it can never drift from what pip installed. The distribution is
# ``omg-llmkit`` (the import name is ``llmkit``); a source tree with no dist
# metadata falls back to a sentinel instead of raising at import.
try:
    __version__ = _version("omg-llmkit")
except PackageNotFoundError:  # pragma: no cover - source tree without an install
    __version__ = "0.0.0+unknown"

__all__ = [
    "LogDeliveryPolicy",
    "flush_llm_logs",
    "flush_llm_logs_async",
    # Providers + config
    "LLMProviderInterface",
    "Provider",
    "LLMClientConfig",
    "configure_llm_client",
    "build_provider",
    "make_provider",
    # Logging
    "LLMCallRecord",
    "RequestSnapshot",
    "RequestOutcome",
    "OutcomeErrorItem",
    "LogSink",
    "LocalYamlLogSink",
    "configure_llm_logging",
    "get_log_sink",
    "get_logging_health",
    "LoggingHealth",
    "LoggingFailure",
    "get_diagnostics_health",
    "DiagnosticsHealth",
    "DiagnosticLoss",
    "default_log_dir",
    # Response cache (host-pluggable; off until configured)
    "LLMCache",
    "LLMCacheEntry",
    "InMemoryLLMCache",
    "configure_llm_cache",
    "get_llm_cache",
    "llm_cache_key",
    # Run scoping (tag every record + index line with a run id)
    "RUN_ID_ENV_VAR",
    "get_run_id",
    "run_scope",
    "set_run_id",
    # Rate limiting
    "configure_rate_limit",
    "get_rate_limit_config",
    "get_rate_limit_policy",
    "RateLimitConfig",
    "RateLimitPolicy",
    "DEFAULT_RATE_LIMIT_POLICY",
    "RateLimitSlot",
    "rate_limit_acquire_async",
    "rate_limit_acquire_sync",
    # Backpressure observability (adaptive concurrency limit changes)
    "backpressure_callback",
    "BackpressureCallback",
    "BackpressureEvent",
    # Retries (transient-error recovery, on by default via RetryPolicy)
    "RetryPolicy",
    "DEFAULT_RETRY_POLICY",
    "NO_RETRY",
    "retry_progress_callback",
    "RetryProgressCallback",
    # Structured + plain-text call functions (the public call surface)
    "structured_llm_call",
    "structured_llm_call_sync",
    "text_llm_call",
    "text_llm_call_sync",
    "text_llm_call_stream",
    "text_llm_call_stream_sync",
    "tool_llm_call",
    "tool_llm_call_stream",
    "tool_llm_call_stream_sync",
    "tool_llm_call_sync",
    # Decision call (closed questions answered with probabilities)
    "decision_llm_call",
    "decision_llm_call_sync",
    "DecisionQuestion",
    "PredicateQuestion",
    "ChoiceQuestion",
    "ChoiceOption",
    "ScoreQuestion",
    "ScoreLevel",
    "DecisionAnswer",
    "PredicateAnswer",
    "ChoiceAnswer",
    "ChoiceProbability",
    "ScoreAnswer",
    "ScoreProbability",
    "DecisionResult",
    "STREAM_ABANDONED_ERROR",
    "capture_llm_log_paths",
    "capture_llm_records",
    "LLMCallOptions",
    "Unset",
    "UNSET",
    "DEFAULT_SCHEMA_REPAIRS",
    "DEFAULT_TEMPERATURE",
    "Message",
    "ChatMessage",
    "ReasoningEffort",
    "ServiceTier",
    "AssistantToolMessage",
    "ToolResultMessage",
    "ToolDefinition",
    "ToolName",
    "ToolChoice",
    "ToolCall",
    "ToolCallResult",
    "ToolComposeResult",
    "TextDeltaEvent",
    "TokenUsage",
    "tool_result_message",
    "TOOL_ERROR_PREFIX",
    # JSON-schema-dict structured output (build-once-reuse helper)
    "model_from_json_schema",
    # Exception handling
    "LLM_RECOVERABLE_ERRORS",
    "LLM_TRANSPORT_ERRORS",
    "LLM_SCHEMA_ERRORS",
    "LLM_TOOL_ERRORS",
    "LLM_BACKPRESSURE_ERRORS",
    "LLM_CONTENT_FILTER_ERRORS",
    "LLM_OUTPUT_LIMIT_ERRORS",
    "LlmkitError",
    "LLMClientNotConfiguredError",
    "CircuitOpenError",
    "OutputLimitDiagnostics",
    "OutputLimitError",
    "ProviderFailureError",
    "ReasoningEffortUnsupportedError",
    "ResultValidationError",
    "ComposeUnsupportedError",
    "ContentFilterError",
    "DecisionRefusedError",
    "DecisionRouteUnsupportedError",
    "FinishReasonError",
    "ServiceTierUnsupportedError",
    "ServiceUnavailableError",
    "TransientProviderError",
    "SchemaEngineError",
    "StructuredOutputError",
    "ToolArgumentError",
    "ToolChoiceUnsupportedError",
    "UnsupportedSchemaError",
    # Package metadata
    "__version__",
]
