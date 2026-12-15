"""llmkit's public call surface: one module per call family.

Every call builds an :class:`~llmkit.LLMCallRecord` (prompt, schema, response,
duration, resolved model/provider, approximate cost, any provider error) and
submits it for bounded delivery to the configured log sink. Ordinary sink
exceptions are caught. Calls wait at most 100 ms for delivery by default.
Cancelled and abandoned streams submit without waiting. See :mod:`llmkit.capture`
for capture and cancellation behavior.

Each async call snapshots the prompt and offered tools when its body first
executes, before cache access or rate-limit waits. Streams do so on their first
advancement; synchronous wrappers inherit the async execution boundary. Keep
inputs stable while copying. Internal retries use the same private baseline,
with separate working data for transport and separate copies for records.
Records retain the original ``prompt`` plus ordered prepared ``requests``.

The provider transport lives in :mod:`llmkit._litellm` (LiteLLM, with
``instructor`` for structured output); these functions own the logging,
retry and cost-recording contract *around* it. Four adjacent concerns are
factored out: the three-layer option merge in :mod:`llmkit.options`, the record
sink seam and capture context managers in :mod:`llmkit.capture`, the retry
loops in :mod:`llmkit.retry`, and the response cache the buffered families and
the text stream read through in :mod:`llmkit.cache`.

The families:

* :mod:`~llmkit.calls.structured` — a validated Pydantic instance back;
* :mod:`~llmkit.calls.text` — buffered plain text;
* :mod:`~llmkit.calls.stream` — streamed plain text;
* :mod:`~llmkit.calls.tool` — one tool-enabled turn;
* :mod:`~llmkit.calls.tool_stream` — one tool-enabled turn, streamed: text
  deltas, then the same completed result;
* :mod:`~llmkit.calls.decision` — closed questions answered with
  probabilities by a decision model, the one family that is not a chat
  completion (no response cache, through ``litellm.adecisions``);
* ``_shared`` — what every family does once per call, so the next one added
  does not become another copy.
"""

from llmkit.calls.decision import decision_llm_call, decision_llm_call_sync
from llmkit.calls.stream import (
    STREAM_ABANDONED_ERROR,
    text_llm_call_stream,
    text_llm_call_stream_sync,
)
from llmkit.calls.structured import structured_llm_call, structured_llm_call_sync
from llmkit.calls.text import text_llm_call, text_llm_call_sync
from llmkit.calls.tool import tool_llm_call, tool_llm_call_sync
from llmkit.calls.tool_stream import tool_llm_call_stream, tool_llm_call_stream_sync

__all__ = [
    "STREAM_ABANDONED_ERROR",
    "decision_llm_call",
    "decision_llm_call_sync",
    "structured_llm_call",
    "structured_llm_call_sync",
    "text_llm_call",
    "text_llm_call_stream",
    "text_llm_call_stream_sync",
    "text_llm_call_sync",
    "tool_llm_call",
    "tool_llm_call_stream",
    "tool_llm_call_stream_sync",
    "tool_llm_call_sync",
]
