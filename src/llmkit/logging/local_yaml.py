"""The shipped default sink: one YAML file per call, plus an index line.

Stays one class. Its methods share the frozen-once log directory and its
one-time fallback, the once-resolved retention bound, the announce latch, the
prune throttle and four warn-once latches, so carving write / index / retention apart would
relocate the coupling rather than reduce it.
"""

from __future__ import annotations

import contextlib
import enum
import functools
import inspect
import json
import logging
import os
import re
import stat
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from importlib import metadata
from pathlib import Path
from typing import Any, cast, override

import yaml

from llmkit._diagnostics import report
from llmkit._latch import OnceLatch
from llmkit.logging._blobs import elide_blobs
from llmkit.logging._health import FailureStage, WriteOutcome
from llmkit.logging._paths import (
    FALLBACK_ERRNOS,
    FILENAME_TIMESTAMP_FORMAT,
    LOG_DIR_ENV_VAR,
    LOG_ENV_VAR,
    LOG_RETENTION_ENV_VAR,
    MAX_FILENAME_ATTEMPTS,
    blank_is_unset,
    is_prunable_name,
    oneline,
    open_private,
    per_user_log_dir,
    resolve_default_log_dir_detail,
    safe_path_component,
)
from llmkit.logging._yaml import LogSafeDumper
from llmkit.logging.record import INDEX_FILENAME, LLMCallRecord

# Named explicitly rather than via ``__name__`` so every module in this package
# keeps emitting under the one logger name operators already filter on.
logger = logging.getLogger("llmkit.logging")


#: Default age bound for the per-call YAML files (and rotated index
#: generations): files older than this many days are pruned. ``None`` on the
#: sink keeps everything forever. A sink built without ``retention_days``
#: uses it only when ``LLMKIT_LOG_RETENTION_DAYS`` is unset.
DEFAULT_RETENTION_DAYS = 30

#: Default size bound for the active ``index.jsonl``: past this many bytes it
#: is rotated to a date-stamped sibling (which then ages out under the same
#: retention policy). ``None`` on the sink disables size rotation only.
DEFAULT_MAX_INDEX_BYTES = 50 * 2**20

#: The version of the on-disk record format this sink writes, stamped as
#: ``format_version`` into every YAML body and ``index.jsonl`` line. The
#: per-call YAML keys and the index line keys are a contract that only grows:
#: adding a key (nullable, so an older file simply lacks it) never changes
#: this number; removing, renaming or retyping a key, moving a key within the
#: index line, or changing the shape of the header's first line does, and
#: ships in an announced breaking release.
RECORD_FORMAT_VERSION = 1

#: The reader's guide the sink writes into every folder it writes records to.
GUIDE_FILENAME = "README.md"

# The guide's first line. A ``README.md`` whose first line is not this marker
# is someone else's file and is never touched.
_GUIDE_MARKER = re.compile(r"<!-- llmkit log guide; format_version: (\d+) -->")

# What a reader opening this folder cold cannot learn from the records
# themselves. Kept short: the records are meant to explain themselves.
_GUIDE_TEXT = """\
<!-- llmkit log guide; format_version: {format_version} -->
# LLM call logs written by llmkit

For record format version {format_version}; check each record's `format_version`.

- **One `.yaml` file is one attempt.** Attempts share a `call_id`. A failed attempt's `retry` is
  `final:<reason>` where its call failed, else `retrying` (last, if cut off in a wait). If null or
  missing (another retry loop, an older file), a call failed if its highest `attempt` is an error.
- **Header line 1**, the verdict: `# ok|ERROR | feature/label | model | schema | <ms>ms | $<cost>`.
  `$?` means no cost estimate (no completion arrived, an unpriced model, a stream without usage).
- **Header line 2**: start time, `call=<first 8 of call_id> attempt=<n>`, `repairs=<n>` (re-asks;
  tool retries count on the next attempt), `cache=hit` (`source_call_id` is the original), `retry=`.
- **The body** lists metadata, then `error`, `partial_text` (truncated, filtered or rejected
  answer), `response` (answer as data), `prompt`, `requests` and `questions` (decisions) in order.
  On a structured call each request's `outcome` is `accepted`, or `rejected` with its `errors`.
- **A missing key** means the file predates the key, not that the value was null.
- **`data:<type>;llmkit-elided,bytes=<n>,sha256=<hex>`** replaced an inline file over the
  sink's blob limit; `bytes` and `sha256` describe the decoded original.
- **`index.jsonl`** rotates after a day with age retention, or independently by size; then only
  timestamped generations may exist. Lines can outlive their YAML. A line without `file` counts
  `dropped` records lost unwritten, for `reason` (`select(.dropped)`). YAML names end in 8 random
  hex digits. `run_id` is null unless `run_scope`, `set_run_id` or `LLMKIT_RUN_ID` sets it.

Use `head -qn1 *.yaml` for verdicts, `grep -l 'retry=final' *.yaml` for failed calls,
`grep -l '^# ERROR' *.yaml` for failed attempts. Without `retry`, find failed calls in Bash:
```bash
pattern='^index(-[0-9]{{4}}(-[0-9]{{2}}){{2}}T([0-9]{{2}}-){{3}}[0-9]{{6}})?[.]jsonl$'
for f in index*.jsonl; do if [[ -f $f && $f =~ $pattern ]]; then cat "$f"; fi; done |
  jq -s 'map(select(.file)) | group_by(.call_id)[] | max_by(.attempt) | select(.error) | .file'
```
"""

#: The longest ``error`` the index line carries, in characters. A longer one
#: is cut and ends with :data:`INDEX_ERROR_TRUNCATED`; the YAML body keeps the
#: whole text. Bounded so an index line stays short enough to append whole.
INDEX_ERROR_MAX_CHARS = 500

#: What ends an ``error`` the index line cut short.
INDEX_ERROR_TRUNCATED = " [truncated; the full error is in the YAML file]"

# The exception class an ``error`` string names: the text before its first
# colon, as ``error_text`` builds it, when that text is a (dotted) identifier.
_ERROR_TYPE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")

# A line width PyYAML never reaches, so it folds no scalar across lines.
_NO_FOLDING = 2**31 - 1

# Retention housekeeping runs at most this often per sink instance, so the
# per-write cost of a bounded log dir stays one monotonic-clock read.
_PRUNE_INTERVAL_SECONDS = 3600.0


class _NotPassed(enum.Enum):
    """``retention_days`` was not passed, so the environment may set it."""

    TOKEN = 0

    @override
    def __repr__(self) -> str:
        return f"<from {LOG_RETENTION_ENV_VAR}, else {DEFAULT_RETENTION_DAYS}>"


_NOT_PASSED = _NotPassed.TOKEN

# The ``transform`` hook's type: return the record to write, or ``None`` to
# skip it.
_RecordTransform = Callable[[LLMCallRecord], "LLMCallRecord | None"]


class _TransformContractError(TypeError):
    """A ``transform`` hook returned neither an :class:`LLMCallRecord` nor ``None``.

    Its own type, like the registry's ``_SinkContractError``, keeps the
    warn-once latch's signature distinct from a hook that raises a genuine
    ``TypeError``. It carries no message: the caller words the warning.
    """


@functools.cache
def _installed_version() -> str:
    """The installed ``omg-llmkit`` distribution version, read once.

    Stamped as ``llmkit_version``: the version the package metadata names,
    not the exact commit of a source checkout. The fallback matches
    ``llmkit.__version__``'s; that attribute is not imported here because this
    module loads while ``llmkit`` itself is still initializing.
    """
    try:
        return metadata.version("omg-llmkit")
    except metadata.PackageNotFoundError:  # pragma: no cover - source tree without an install
        return "0.0.0+unknown"


def _repair_count(requests: object) -> int:
    """How many requests in one attempt re-ask the model about a rejected answer.

    A structured call's in-call schema repair and a tool turn's re-ask after
    rejected arguments are recorded with ``repair`` set. A refused-temperature
    reissue repeats the request it replaces, with the same flag and the same
    messages, so an entry whose messages equal the previous entry's is that
    reissue and is not counted again. Anything that is not a list of mappings
    (a ``transform`` hook may rewrite ``requests``) counts what it can. An
    entry's ``outcome`` is not consulted: this counts re-asks, and an exhausted
    repair's last rejected round asked nothing more.
    """
    if not isinstance(requests, list):
        return 0
    count = 0
    previous: object = None
    for entry in cast("list[object]", requests):
        if not isinstance(entry, dict):
            previous = None
            continue
        snapshot = cast("dict[str, object]", entry)
        messages = snapshot.get("messages")
        if snapshot.get("repair") is True and messages != previous:
            count += 1
        previous = messages
    return count


def _written_requests(requests: object) -> object:
    """``requests`` as written: every mapping entry carries an ``outcome`` key.

    An entry without one (a send that was never judged, a lane that records no
    outcome, a snapshot built by hand with the original four keys) is copied
    with ``outcome: None`` added last, so the written keys keep their order and
    the record's own entries are never changed. Anything that is not a list of
    mappings (a ``transform`` hook may rewrite ``requests``) passes through.
    Runs on the body as built, after any blob elision, so both write paths
    agree.
    """
    if not isinstance(requests, list):
        return requests
    written: list[object] = []
    for entry in cast("list[object]", requests):
        mapping = cast("dict[object, object]", entry) if isinstance(entry, dict) else None
        if mapping is not None and "outcome" not in mapping:
            written.append({**mapping, "outcome": None})
        else:
            written.append(cast("object", entry))
    return written


def _error_type(error: object) -> str | None:
    """The exception class name an ``error`` string starts with, or ``None``.

    llmkit writes ``error`` as ``"<ExceptionType>: <message>"``, or the bare
    type name when the exception has no message. A string of another shape (a
    record built by hand, a ``transform`` that rewrote it) yields ``None``
    rather than a guess, and so does a value that is not a string at all, so a
    malformed record is still written.
    """
    if not isinstance(error, str) or not error:
        return None
    head = error.split(":", 1)[0]
    return head if _ERROR_TYPE.fullmatch(head) else None


def _index_has_old_call(index: Path, cutoff: float) -> bool:
    """Completion order can differ from start order. Ignore unusable rows individually."""
    with index.open("rb") as lines:
        for line in lines:
            try:
                row = cast("object", json.loads(line.decode("utf-8")))
                if not isinstance(row, dict):
                    continue
                value = cast("dict[str, object]", row).get("timestamp")
                if not isinstance(value, str):
                    continue
                started = datetime.fromisoformat(value)
                if started.tzinfo is not None and started.timestamp() <= cutoff:
                    return True
            except (ValueError, OverflowError, RecursionError):
                continue
    return False


def _rotate_index(index: Path, now: float) -> None:
    """Reserve a generation before replacing it, even on a coarse clock."""
    instant = datetime.fromtimestamp(now, UTC)
    for offset in range(MAX_FILENAME_ATTEMPTS):
        stamp = (instant + timedelta(microseconds=offset)).strftime(FILENAME_TIMESTAMP_FORMAT)
        generation = index.with_name(f"index-{stamp}.jsonl")
        try:
            with open(generation, "xb", opener=open_private):
                pass
        except FileExistsError:
            continue
        try:
            os.replace(index, generation)
        except OSError:
            generation.unlink(missing_ok=True)
            raise
        return
    raise FileExistsError("could not reserve a unique log index generation")


def _index_error(error: object) -> str | None:
    """``error`` as the index line carries it: whole, or cut and marked.

    A value that is not a string (a contract-breaking record) passes through
    unchanged, as it did before the bound existed.
    """
    if not isinstance(error, str):
        return cast("str | None", error)
    if len(error) <= INDEX_ERROR_MAX_CHARS:
        return error
    return error[:INDEX_ERROR_MAX_CHARS] + INDEX_ERROR_TRUNCATED


def _usage_count(usage: object, key: str) -> int | None:
    """One token count from a record's ``usage`` mapping, or ``None``."""
    if not isinstance(usage, dict):
        return None
    value = cast("dict[str, object]", usage).get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class _ProcessId:
    """``<pid>-<random>``: which process wrote a record, unique across pid reuse.

    The random part is drawn again after ``fork``, so a child never shares
    its parent's id.
    """

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._pid: int = -1
        self._value: str = ""

    def get(self) -> str:
        pid = os.getpid()
        with self._lock:
            if pid != self._pid:
                self._pid, self._value = pid, f"{pid}-{uuid.uuid4().hex[:8]}"
            return self._value


_process_id = _ProcessId()


def _reset_process_id_after_fork() -> None:
    """A fresh id and an unheld lock in a forked child."""
    global _process_id
    _process_id = _ProcessId()


if sys.platform != "win32":
    os.register_at_fork(after_in_child=_reset_process_id_after_fork)


# One process-wide latch for an invalid LLMKIT_LOG_RETENTION_DAYS, so every
# sink that reads the same bad value does not warn again.
_retention_env_latch = OnceLatch()


def _validate_retention_days(retention_days: object) -> None:
    if retention_days is not None and (type(retention_days) is not int or retention_days < 1):
        raise ValueError(
            "retention_days must be an integer >= 1 or None "
            + f"(None keeps every log forever), got {retention_days!r}"
        )


def _parse_retention_env(value: str) -> int | None:
    """A non-blank ``LLMKIT_LOG_RETENTION_DAYS`` value as ``retention_days``.

    A decimal integer ``>= 1`` is a number of days; ``forever`` (any case)
    keeps every file. Anything else, ``0`` included for the reason the
    constructor rejects it, raises :class:`ValueError`.
    """
    text = value.strip()
    if text.casefold() == "forever":
        return None
    if re.fullmatch(r"[0-9]+", text) and int(text) >= 1:
        return int(text)
    raise ValueError(
        f"{LOG_RETENTION_ENV_VAR} must be a whole number of days >= 1 or 'forever', got {value!r}"
    )


class _AttemptStage:
    """Whether a write attempt is at a step that tests the folder itself.

    Set around creating the log folder and opening the record's temporary
    file: a :data:`~llmkit.logging._paths.FALLBACK_ERRNOS` error there means
    the folder cannot hold files, while the same error from any later step
    (dumping, publishing) does not. A flag rather than a match on the
    exception object, because the cleanup after a failed open can replace
    the open's exception with its own, carrying the same ``errno``.
    """

    __slots__: tuple[str, ...] = ("at_location",)

    def __init__(self) -> None:
        self.at_location: bool = False


# The fallback's one WARNING, a message and its arguments.
_LocationWarning = tuple[str, tuple[object, ...]]


def _error_text(exc: OSError) -> str:
    """``"ExceptionType: reason"`` without the path the message repeats."""
    return f"{type(exc).__name__}: {exc.strerror or exc}"


def _callable_name(func: object) -> str:
    """A callable's qualified name for a warning, without calling its ``__repr__``."""
    name = getattr(func, "__qualname__", None)
    return name if isinstance(name, str) else type(func).__qualname__


def _publish(part: Path, final: Path) -> bool:
    """Give the finished temporary file *part* its final name, never clobbering.

    A hard link fails with ``FileExistsError`` instead of replacing a file
    already at *final*, so ``False`` (name taken) asks the caller to retry
    under a fresh name. Removing *part* after linking is best-effort: the
    record is already published, and :meth:`_prune
    <LocalYamlLogSink._prune>` sweeps a leftover ``.part``.

    Where the filesystem has no hard links, *part* is renamed to *final*
    after checking the name is free, so nothing appears under *final* until
    it is complete. The check and the rename are not one atomic step, but
    the exclusively created *part* already reserves *final* against every
    other llmkit writer, which must create the same ``.part`` name before
    publishing to it; only a foreign process writing that exact
    timestamped, uuid-suffixed name in between could be overwritten.
    """
    try:
        os.link(part, final)
    except FileExistsError:
        return False
    except OSError:
        if os.path.lexists(final):
            return False
        os.replace(part, final)
        return True
    with contextlib.suppress(OSError):
        part.unlink()
    return True


class LocalYamlLogSink:
    """Default sink: one YAML file per call under ``log_dir``, plus a
    compact append-only ``index.jsonl`` summarising every call.

    The per-call YAML is laid out **verdict-first** — a one-line summary
    comment header (status / feature / model / schema / duration / cost),
    then the small metadata fields (including the request-shaping knobs:
    temperature, max_tokens, reasoning_effort), with the large
    ``partial_text``, ``response``, ``prompt`` and ``requests`` blobs last — so a reader (a human, but in practice mostly
    a coding agent) learns what happened from the head of the file without
    paying to scan the whole prompt. The body is dumped with
    :class:`LogSafeDumper`, so the file is always ``yaml.safe_load``-able —
    plain tags only, never ``!!python/object``. ``index.jsonl`` carries one
    short line per attempt, plus a payload-free marker line without ``file``
    for records lost before any write (see :meth:`write_drop_markers`). An
    attempt's line holds (file, timestamp, feature, label, model, provider,
    schema, run_id, call_id, attempt, whether the response cache answered it,
    duration, queue wait, time to first chunk, cost, error, the requested and
    served service tier, the repair count, the error type, the token counts,
    the process id, the transport and the two format stamps) so
    cross-call questions — "which calls errored / were slowest / most
    expensive / served from cache / the last call for feature X" —
    are a single small scan instead of globbing and parsing every YAML. The
    index is deliberately compact: per-call request knobs (temperature,
    max_tokens, reasoning_effort) live only in the per-call YAML. The one
    exception is the requested service tier, which the index carries beside
    the served one as its comparison key, so a single scan finds every call
    whose provider served a different tier than the one asked for.

    ``log_dir=None`` (the default) resolves via :func:`default_log_dir` at
    the first write and freezes the answer for the sink's lifetime, so a
    mid-run ``chdir`` cannot split logs across directories; an explicit path
    is frozen the same way, made absolute at construction (symlinks intact)
    so a *relative* one names one directory forever rather than following
    the process around. The first successful write emits one INFO naming the
    absolute directory and the retention policy — before anything is ever
    pruned. On POSIX the sink creates the leaf directory with mode ``0o700``
    and new log files with mode ``0o600``; this does not cover intermediate
    directories or pre-existing files. Existing directory permissions are
    preserved, but sharing the directory alone does not grant read access to
    new log files. At the project-root default location, a best-effort
    ``.gitignore`` seed reduces accidental commits whoever created the
    directory (an existing ``.gitignore`` is left alone); forced staging is
    possible. Every folder the sink writes to also gets a short reader's
    guide, ``README.md`` (see :meth:`_seed_guide`), and every record and index
    line carries ``format_version`` (:data:`RECORD_FORMAT_VERSION`) and
    ``llmkit_version``.

    **The default location falls back once.** When ``log_dir`` was not given,
    ``LLMKIT_LOG_DIR`` is unset, and the project-root folder cannot hold
    files, the sink moves to the per-user state directory instead of losing
    every record: a file where ``data`` or ``data/llm-logs`` must be, a
    read-only project, or a current directory deleted under the process (no
    project can then be found at all). Only the errors in
    :data:`~llmkit.logging._paths.FALLBACK_ERRNOS`, raised while creating the
    folder or opening the first record's file, move it; a full disk or any
    other error fails visibly as before. The move happens only before the
    sink's first successful write, so a project folder that has taken a
    record is kept for the life of the sink, and a sink that moved stays
    moved. It is reported once per sink: one WARNING naming the project
    folder (or why there is none) and the per-user one, and the first record
    written there counts as ``degraded`` at the ``location`` stage in
    :func:`~llmkit.logging.get_logging_health`. No ``.gitignore`` is seeded
    in the per-user folder. An explicit ``log_dir=`` or ``LLMKIT_LOG_DIR`` is
    the caller's choice and never moves.

    After appending, at most hourly, rotate the index if any call started
    at least 24 hours ago or the file exceeds ``max_index_bytes`` (50 MiB).
    Setting that limit to ``None`` disables size rotation only. Setting
    ``retention_days=None`` disables both daily rotation and deletion of old
    records and generations. With regular writes, the oldest entries last
    roughly one day beyond retention because generations age from their
    last append. Inactivity, concurrent writers and failed housekeeping
    can delay removal indefinitely. A fixed deadline requires external cleanup.
    **Pruning removes only file names llmkit generates**: per-call
    ``{timestamp}_{feature}_{label}_{uuid8}.yaml`` records, rotated
    ``index-{timestamp}.jsonl`` generations, and a stale hidden
    ``.{record}.part`` file a write cut short left behind. A co-located file
    llmkit did not name — ``docker-compose.yaml``, ``index-notes.jsonl``, a
    consumer's ``trace_*.yaml`` — is never pruned, so its owner must clean it
    up. Matching is by the whole name, not ownership: a foreign file whose
    entire name has the generated shape is still swept.

    When ``retention_days`` is not passed, the sink reads
    ``LLMKIT_LOG_RETENTION_DAYS`` at its first write (or first read of
    :attr:`retention_days`): a whole number of days ``>= 1``, or ``forever``
    for ``None``; unset or blank means 30. Any other value disables age
    pruning for this sink, with one warning and a degraded ``housekeeping``
    entry in :func:`~llmkit.logging.get_logging_health`, and never raises. An
    explicit ``retention_days=``, ``None`` included, always wins over the
    environment.

    Both bounds take a *positive* value or ``None``; ``0`` and negatives are
    rejected at construction rather than given one of their two plausible
    meanings (see :meth:`__init__`).

    ``transform`` rewrites or skips each record before it is serialized, the
    supported way to redact what reaches disk while keeping the built-in
    health counts, path capture and warnings. It runs inside every write
    through this sink (the delivery worker, :func:`~llmkit.logging.write_llm_log`
    and the write methods called directly), and the filename, summary header,
    YAML body and index line all come from the record it returns. It should
    return a new record, typically ``dataclasses.replace(record, ...)``,
    rather than mutate the one it receives: that object is shared with
    :func:`~llmkit.capture.capture_llm_records`, which keeps returning the
    original. Returning ``None`` writes nothing and counts the record as
    ``skipped`` in :func:`~llmkit.logging.get_logging_health`. A hook that
    raises an :class:`Exception`, or returns anything else, writes nothing
    and counts as a ``failed`` record at the ``transform`` stage; its warning
    and the health entry name the exception type (and, for a raise, where
    it was raised) but never its message or traceback, which may quote the
    data being redacted. ``feature`` and ``label`` are identifiers, not
    redactable content: failure reports always carry the original values.

    Records hold inline images and files verbatim by default, at least twice
    per attempt (``prompt`` and each ``requests[].messages``).
    ``max_inline_blob_bytes`` is the opt-in limit: each string in ``prompt``,
    ``response``, ``tool_calls`` or a ``requests[].messages`` that is wholly a
    base64 ``data:`` URL whose decoded payload exceeds that many bytes is
    written as ``data:<media type>;llmkit-elided,bytes=<n>,sha256=<hex>``,
    where ``bytes`` and ``sha256`` describe the decoded original. It applies
    after ``transform``, to the record the hook returns, and it
    builds a new record: ``capture_llm_records()`` keeps the original bytes.
    ``error``, ``partial_text``, ``tools`` and ``requests[].settings`` are not
    walked, and raw base64, a ``data:`` URL inside a longer string and one
    that is not base64 or does not decode are written unchanged.
    """

    def __init__(
        self,
        log_dir: Path | None = None,
        *,
        retention_days: int | None | _NotPassed = _NOT_PASSED,
        max_index_bytes: int | None = DEFAULT_MAX_INDEX_BYTES,
        transform: Callable[[LLMCallRecord], LLMCallRecord | None] | None = None,
        max_inline_blob_bytes: int | None = None,
    ) -> None:
        """Configure the sink, validating the growth bounds eagerly.

        An explicit ``log_dir`` is made absolute here so the directory the
        sink freezes cannot move under a later ``chdir``.

        Both bounds stay assignable attributes afterwards. Assigning
        ``retention_days`` is validated like the argument and, like it, wins
        over ``LLMKIT_LOG_RETENTION_DAYS``; ``max_index_bytes`` is a plain
        attribute, so assigning ``sink.max_index_bytes = 0`` later reopens the
        hole. Configure the sink once, at startup, as the module docstring
        describes.

        ``transform`` is fixed here and has no public attribute; see the
        class docstring for what it does. It must be a synchronous callable:
        it runs on the thread doing the write, which has no event loop to
        await a coroutine on.

        ``max_inline_blob_bytes`` is fixed here too, with no public
        attribute: ``None`` (the default) writes inline ``data:`` URLs whole,
        and a positive integer replaces each one whose decoded payload is
        larger with a marker (see the class docstring).

        Raises:
            ValueError: if ``retention_days``, ``max_index_bytes`` or
                ``max_inline_blob_bytes`` is set to anything other than a
                positive non-bool integer or ``None``. ``0`` is rejected rather than read as
                "unlimited": the prune cutoff would be *now*, so the first
                write deletes every log in the directory — including the file
                that write just produced, whose path it still returns.
                ``None`` is the opt-out for both (disable age cleanup / disable
                size rotation). Validation lives in the constructor, not the write
                path, because a host's configuration mistake should be a loud
                one-line fix at startup — the write path is best-effort by
                contract and would degrade this to a warning.
            TypeError: if ``log_dir`` is neither a :class:`~pathlib.Path` nor
                ``None``. A ``str`` would otherwise fail deep in the first
                write, where the best-effort swallow turns "every log is
                lost" into one warning. Also if ``transform`` is neither
                ``None`` nor a callable, or is an ``async`` function, whose
                un-awaited coroutine would otherwise count every record as
                a failed transform.
        """
        if retention_days is not _NOT_PASSED:
            _validate_retention_days(retention_days)
        if max_index_bytes is not None and (
            type(max_index_bytes) is not int or max_index_bytes < 1
        ):
            raise ValueError(
                "max_index_bytes must be an integer >= 1 or None "
                + f"(None disables size rotation only), got {max_index_bytes!r}"
            )
        if max_inline_blob_bytes is not None and (
            type(max_inline_blob_bytes) is not int or max_inline_blob_bytes < 1
        ):
            raise ValueError(
                "max_inline_blob_bytes must be an integer >= 1 or None "
                + f"(None writes inline data: URLs whole), got {max_inline_blob_bytes!r}"
            )
        # Deliberate runtime guard at a public boundary, like the one in
        # configure_llm_logging: the annotation says Path, but an untyped
        # caller's "logs" string would only surface at the first write.
        if log_dir is not None and not isinstance(log_dir, Path):  # pyright: ignore[reportUnnecessaryIsInstance]  # runtime guard at public boundary
            raise TypeError(  # pyright: ignore[reportUnreachable]  # reachable from untyped callers
                f"log_dir must be a Path or None, got {type(log_dir).__name__}"
            )
        if transform is not None:
            if not callable(transform):
                raise TypeError(  # pyright: ignore[reportUnreachable]  # reachable from untyped callers
                    f"transform must be a callable or None, got {type(transform).__name__}"
                )
            # An object whose __call__ is async is just as unusable as an
            # async function, and iscoroutinefunction() does not look there.
            if inspect.iscoroutinefunction(transform) or inspect.iscoroutinefunction(
                type(transform).__call__
            ):
                raise TypeError(
                    "transform must be a synchronous function; an async one cannot be "
                    + "awaited on the thread that writes the log"
                )
        self._log_dir: Path | None = None if log_dir is None else log_dir.absolute()
        # Until resolved, a sink built without retention_days still owes the
        # LLMKIT_LOG_RETENTION_DAYS read; the lock makes that read happen once.
        self._retention_pending: bool = retention_days is _NOT_PASSED
        self._retention_days: int | None = (
            DEFAULT_RETENTION_DAYS if retention_days is _NOT_PASSED else retention_days
        )
        # "argument", "default" (environment unset), "environment" or
        # "invalid" (environment set to a value it could not use).
        self._retention_source: str = "default" if self._retention_pending else "argument"
        # An invalid environment value, reported once as a degraded
        # housekeeping outcome by the next successful write.
        self._retention_error: ValueError | None = None
        self._retention_lock: threading.Lock = threading.Lock()
        self.max_index_bytes: int | None = max_index_bytes
        # True once the default resolution chose the project-root location —
        # the one case where the sink seeds a .gitignore (when none exists).
        self._seed_gitignore: bool = False
        # True once this sink has tried the seed for an existing directory, so
        # the steady-state write does not retry it; a directory the sink
        # (re)creates is always tried.
        self._seed_checked: bool = False
        # Folders whose reader's guide this sink has already checked. A folder
        # the sink (re)creates is dropped from it, so its guide is written again.
        self._guided: set[Path] = set()
        # True while a failure to use the project-root default may still move
        # the sink to the per-user folder: set when default resolution picks
        # that folder, cleared by the move and by the first successful write.
        self._may_fall_back: bool = False
        # What a fallback still owes, each taken once: the WARNING, emitted
        # at the next write attempt, and the error, reported as a degraded
        # "location" outcome by the next successful write.
        self._location_warning: _LocationWarning | None = None
        self._location_error: OSError | None = None
        # Guards resolving the default folder, the move, and the two above.
        self._location_lock: threading.Lock = threading.Lock()
        self._announced: bool = False
        # True only for the registry's import-time default, the one sink
        # ``LLMKIT_LOG`` can turn off; the first-write notice says which.
        self._env_switch_applies: bool = False
        self._last_prune: float | None = None
        self._yaml_latch: OnceLatch = OnceLatch()
        self._index_latch: OnceLatch = OnceLatch()
        self._prune_latch: OnceLatch = OnceLatch()
        self._transform: _RecordTransform | None = transform
        self._transform_latch: OnceLatch = OnceLatch()
        self._max_inline_blob_bytes: int | None = max_inline_blob_bytes

    @property
    def retention_days(self) -> int | None:
        """The age bound in days, or ``None`` when files are kept forever.

        For a sink built without ``retention_days``, the first read (or first
        write) resolves ``LLMKIT_LOG_RETENTION_DAYS`` and freezes the answer;
        an invalid value reads as ``None``. Assigning validates like the
        constructor argument and replaces whatever the environment said.
        """
        if self._retention_pending:
            self._resolve_retention()
        return self._retention_days

    @retention_days.setter
    def retention_days(self, value: int | None) -> None:
        _validate_retention_days(value)
        with self._retention_lock:
            self._retention_days = value
            self._retention_pending = False
            self._retention_source = "argument"
            self._retention_error = None

    def _resolve_retention(self) -> None:
        """Read ``LLMKIT_LOG_RETENTION_DAYS`` once for a sink built without a bound.

        Never raises: an unusable value turns age pruning off for this sink
        (keeping files is the recoverable mistake), warns once per process,
        and is held for the next successful write to report as a degraded
        ``housekeeping`` outcome.
        """
        invalid: ValueError | None = None
        with self._retention_lock:
            if not self._retention_pending:
                return
            raw = blank_is_unset(os.environ.get(LOG_RETENTION_ENV_VAR))
            if raw is not None:
                try:
                    self._retention_days = _parse_retention_env(raw)
                    self._retention_source = "environment"
                except ValueError as exc:
                    self._retention_days = None
                    self._retention_source = "invalid"
                    self._retention_error = invalid = exc
            self._retention_pending = False
        if invalid is not None:
            # Outside the lock: a host handler that reads the sink back must
            # not deadlock on it.
            _ = report(
                logger,
                logging.WARNING if _retention_env_latch.should_warn(invalid) else logging.DEBUG,
                "%s; age-based pruning of LLM logs is off for this sink",
                invalid,
            )

    def _take_retention_error(self) -> ValueError | None:
        with self._retention_lock:
            error, self._retention_error = self._retention_error, None
        return error

    @property
    def log_dir(self) -> Path:
        """The directory this sink writes to.

        A sink constructed without an explicit ``log_dir`` resolves
        :func:`default_log_dir` on first access and freezes the result, so
        every write (and every reader of this property) sees one stable
        directory regardless of later ``chdir`` or environment changes. The
        one exception is the default location's fallback: if the
        project-root folder cannot hold files, the first write moves the
        sink to the per-user state directory (see the class docstring), so
        a value read before the first successful write can change once.
        """
        log_dir = self._log_dir
        if log_dir is None:
            log_dir = self._resolve_default_log_dir()
        return log_dir

    def _resolve_default_log_dir(self) -> Path:
        """Resolve and freeze the default folder, noting a fallback it owes."""
        with self._location_lock:
            if self._log_dir is not None:
                return self._log_dir
            resolved = resolve_default_log_dir_detail()
            self._seed_gitignore = resolved.project_root
            self._may_fall_back = resolved.project_root
            if resolved.cwd_error is not None:
                self._location_error = resolved.cwd_error
                self._location_warning = (
                    "Cannot read the current directory (%s), so no project folder can be "
                    + "found for LLM logs; logging to %s instead. Set %s to choose a location.",
                    (_error_text(resolved.cwd_error), resolved.path, LOG_DIR_ENV_VAR),
                )
            self._log_dir = resolved.path
            return resolved.path

    def _fall_back(self, exc: OSError, failed_dir: Path) -> Path | None:
        """Where to retry after *failed_dir* proved unusable, or ``None`` to fail.

        Moves the sink to the per-user folder when it is still eligible (a
        default project-root folder, no successful write yet). A writer that
        lost the race to another one's move retries in the folder that one
        chose rather than losing its record.
        """
        try:
            target = per_user_log_dir()
        except OSError:
            # A relative XDG_STATE_HOME with no current directory: there is
            # nowhere to go, so the original failure stands.
            return None
        with self._location_lock:
            current = self._log_dir
            if current is not None and current != failed_dir:
                return current
            if not self._may_fall_back:
                return None
            self._may_fall_back = False
            # Cleared before the folder changes, so no writer that sees the
            # new folder can seed a .gitignore there.
            self._seed_gitignore = False
            self._location_error = exc
            self._location_warning = (
                "Cannot write LLM logs to the project folder %s (%s); logging to %s "
                + "instead. Set %s to choose a location.",
                (failed_dir, _error_text(exc), target, LOG_DIR_ENV_VAR),
            )
            self._log_dir = target
        return target

    def _report_location_warning(self) -> None:
        """Emit the fallback's WARNING if one is owed; at most once per sink."""
        if self._location_warning is None:
            return
        warning = self._take_location_warning()
        if warning is not None:
            # Outside the lock: a host handler that reads the sink back must
            # not deadlock on it.
            message, args = warning
            _ = report(logger, logging.WARNING, message, *args)

    def _take_location_warning(self) -> _LocationWarning | None:
        with self._location_lock:
            warning, self._location_warning = self._location_warning, None
        return warning

    def _take_location_error(self) -> OSError | None:
        if self._location_error is None:
            return None
        with self._location_lock:
            error, self._location_error = self._location_error, None
        return error

    def _publish_closing_fallback(self, part: Path, final: Path, log_dir: Path) -> bool:
        """:func:`_publish`, closing the fallback window in the same step.

        While the sink may still fall back, the publish runs under the
        location lock and a record landing in the sink's current folder
        closes the window before the lock is released, so a writer failing
        there a moment later cannot move the sink away from a folder that
        has already taken a record. After that the lock is not taken.
        """
        if not self._may_fall_back:
            return _publish(part, final)
        with self._location_lock:
            published = _publish(part, final)
            if published and log_dir == self._log_dir:
                self._may_fall_back = False
            return published

    def _ensure_log_dir(self, log_dir: Path) -> None:
        """Create ``log_dir`` (``0o700``) if absent; seed ``.gitignore`` when owed.

        Creation is detected via the ``FileExistsError`` branch rather than
        ``exist_ok=True`` so a pre-existing (possibly user-shared) directory
        is never re-chmodded. Only the leaf gets ``0o700``. The ``.gitignore``
        seed applies only to the project-root *default* location — an
        explicit path or env override is the caller's choice, and the
        per-user state directory is normally outside any repository — and there it is
        written whoever created the directory (a checkout, a ``mkdir``, an
        older llmkit), once per sink for an existing directory and on every
        (re)creation. It is exclusive-create, so an existing ``.gitignore``
        is never touched.
        """
        try:
            log_dir.mkdir(parents=True, mode=0o700)
        except FileExistsError:
            if self._seed_checked:
                return
        else:
            self._guided.discard(log_dir)
        if self._seed_gitignore:
            self._seed_checked = True
            try:
                with open(log_dir / ".gitignore", "x", encoding="utf-8") as f:
                    _ = f.write("*\n")
            except FileExistsError:
                # Already seeded (or the user's own file): nothing to report.
                pass
            except Exception:
                # Best-effort: an unseedable .gitignore must not break the
                # write that triggered the seed.
                _ = report(
                    logger,
                    logging.DEBUG,
                    "Could not seed .gitignore in %s",
                    log_dir,
                    exc_info=True,
                )

    def _seed_guide(self, log_dir: Path) -> None:
        """Write the reader's guide into *log_dir* when it is absent or older.

        Runs after a successful write, for every folder the sink writes to
        (explicit, environment-selected, default and fallback alike), once
        per folder per sink and again when the sink recreates the folder.
        An existing ``README.md`` is replaced only when its first line is
        llmkit's marker naming a lower ``format_version``, so an older llmkit
        never overwrites a newer guide and a file without the marker is never
        touched. A replacement is written to a private temporary file and
        moved into place, so it is created owner-only like the records.
        Best-effort, like the ``.gitignore`` seed: a failure is logged at
        DEBUG and never affects the record that triggered it.
        """
        if log_dir in self._guided:
            return
        self._guided.add(log_dir)
        guide = log_dir / GUIDE_FILENAME
        try:
            try:
                # Bytes, bounded: a foreign README.md may be large or not UTF-8.
                with guide.open("rb") as f:
                    head = f.readline(256)
                first_line = head.decode("utf-8", errors="replace").rstrip("\r\n")
            except FileNotFoundError:
                first_line = None
            if first_line is not None:
                marker = _GUIDE_MARKER.fullmatch(first_line)
                if marker is None or int(marker[1]) >= RECORD_FORMAT_VERSION:
                    return
            part = log_dir / f".{GUIDE_FILENAME}.{uuid.uuid4().hex[:8]}.part"
            try:
                with open(part, "x", encoding="utf-8", opener=open_private) as f:
                    _ = f.write(_GUIDE_TEXT.format(format_version=RECORD_FORMAT_VERSION))
                if first_line is None:
                    # Absent: publish without replacing, so a guide (or a
                    # user's README) that appeared meanwhile is kept.
                    _ = _publish(part, guide)
                else:
                    os.replace(part, guide)
            finally:
                part.unlink(missing_ok=True)
        except Exception:
            _ = report(
                logger,
                logging.DEBUG,
                "Could not write the log guide in %s",
                log_dir,
                exc_info=True,
            )

    def _announce_once(self, log_dir: Path) -> None:
        """One INFO after the first successful write: where the logs are.

        Persistence is on by default, so the location (and the retention
        policy, *before* the first prune could ever delete anything) must be
        discoverable without reading the docs. Runs after the file is
        written and outside any ``try``, so the notice goes through
        :func:`~llmkit._diagnostics.report`: a host handler that raises on it
        is contained and counted, and the written record keeps its path.
        """
        if self._announced:
            return
        self._announced = True
        days = self.retention_days
        retention = (
            f"{days}-day retention" if days is not None else "no retention (files kept forever)"
        )
        if self._retention_source == "default":
            retention += f", {LOG_RETENTION_ENV_VAR} changes it"
        elif self._retention_source == "environment":
            retention += f" from {LOG_RETENTION_ENV_VAR}"
        elif self._retention_source == "invalid":
            retention = f"no age-based retention: {LOG_RETENTION_ENV_VAR} is invalid"
        else:
            retention += f" set in code, so {LOG_RETENTION_ENV_VAR} is ignored"
        # Only the import-time default answers to LLMKIT_LOG: a sink set up
        # in code was chosen explicitly, and the registry never reads the
        # variable after that, so naming it as an off switch would mislead.
        off_switch = (
            f"{LOG_ENV_VAR}=off or configure_llm_logging(None) disables"
            if self._env_switch_applies
            else f"set up in code, so {LOG_ENV_VAR}=off does not disable it"
        )
        _ = report(
            logger,
            logging.INFO,
            "llmkit is logging LLM calls to %s (%s; %s)",
            log_dir,
            retention,
            off_switch,
        )

    def write(self, record: LLMCallRecord) -> None:
        """Persist *record* as a YAML file (the :class:`LogSink` contract).

        Returns nothing, per the shared sink contract. Callers that need
        the written path use :meth:`write_returning_path` (or the
        :func:`~llmkit.capture.capture_llm_log_paths` context
        manager, which calls it for the configured file sink).
        """
        _ = self.write_returning_path(record)

    def write_returning_path(self, record: LLMCallRecord) -> Path | None:
        """Persist *record* and return the file path it wrote (or ``None``).

        The file-specific counterpart to :meth:`write`: the per-call YAML
        path is returned so the path-capture primitive
        (:func:`~llmkit.capture.capture_llm_log_paths`) can
        cross-reference it, without that file detail leaking into the shared
        :class:`LogSink` contract. ``None`` is returned when the write
        failed (best-effort: an ordinary write failure, or a host logging
        handler that raises while it is reported, does not break the LLM
        call).
        Behavior is otherwise that of :meth:`write_with_outcome`.
        """
        return self.write_with_outcome(record).path

    def write_with_outcome(self, record: LLMCallRecord) -> WriteOutcome:
        """Persist *record* and report what happened instead of hiding it.

        Internal capability the registry detects structurally: every failure
        this sink swallows (with its usual latched warning) is also returned,
        so :func:`~llmkit.logging.get_logging_health` can count it even when
        the warning is filtered out. The returned outcome's ``path`` is the
        written file, or ``None`` when the write itself failed.

        The filename is ``{timestamp}_{feature}_{label}_{uniquifier}.yaml``:
        the microsecond ``started_at`` stamp keeps the directory naturally
        sortable, ``feature``/``label`` are sanitized and length-clamped with
        :func:`safe_path_component` so neither can escape ``log_dir`` nor
        push the name past the filesystem's component limit, and a short
        ``uuid4`` suffix plus exclusive-create (``mode="x"``) retry loop
        guarantees two records can never share a path or silently overwrite
        each other.

        The body is written under a hidden temporary name outside the
        ``*.yaml`` glob (``.<name>.yaml.part``, exclusive-create, ``0o600``)
        and published by a hard link that fails rather than overwrite, so a
        ``*.yaml`` only ever appears complete: a write cut off mid-file
        (``SIGKILL``, a ``KeyboardInterrupt``, the process ending under the
        delivery worker) can leave only a ``.part`` file, which
        :meth:`_prune` sweeps once it is older than ``retention_days``. On a
        filesystem without hard links the temporary file is renamed to the
        final name once that name is checked free, which publishes it whole
        too.

        Best-effort means *any* :class:`Exception` is swallowed (with a
        warning); such a failure also removes the temporary file.

        With a ``transform`` hook, it runs first and everything above applies
        to the record it returns. A skip returns ``skipped=True`` with no
        path; a failed hook returns ``write_error`` at the ``transform``
        stage, and nothing is written in either case.

        With ``max_inline_blob_bytes``, large inline ``data:`` URLs are
        replaced by markers on a new record after the hook (in the record it
        returns) and before the file is written. A failure there is an
        ordinary write failure, reported at the ``write`` stage.
        """
        if self._retention_pending:
            self._resolve_retention()
        if self._transform is not None:
            transformed = self._apply_transform(self._transform, record)
            if isinstance(transformed, WriteOutcome):
                return transformed
            record = transformed
        try:
            if self._max_inline_blob_bytes is not None:
                record = elide_blobs(record, self._max_inline_blob_bytes)
            filepath = self._write_with_fallback(record)
        except Exception as exc:
            # Best-effort by contract: *any* failure (not just the common
            # OSError/YAMLError/UnicodeError cases) degrades to a warning so an
            # ordinary write failure does not break the LLM call; the warning
            # goes through report(), so a raising host handler is contained and
            # counted too (a blocking one is not). Never BaseException —
            # KeyboardInterrupt/SystemExit must propagate. The latch keeps a
            # *persistently* broken sink from flooding stderr with one traceback
            # per call: the first failure (and any new failure signature) warns,
            # repeats drop to DEBUG.
            if self._yaml_latch.should_warn(exc):
                _ = report(
                    logger,
                    logging.WARNING,
                    "Failed to write LLM invocation log for %s/%s (repeats logged at DEBUG)",
                    record.feature,
                    record.label,
                    exc_info=True,
                )
            else:
                _ = report(
                    logger,
                    logging.DEBUG,
                    "Failed to write LLM invocation log for %s/%s",
                    record.feature,
                    record.label,
                    exc_info=True,
                )
            return WriteOutcome(path=None, write_error=exc)

        self._yaml_latch.succeeded()
        self._announce_once(filepath.parent)
        self._seed_guide(filepath.parent)
        # Best-effort index append, kept separate so an index failure can
        # never lose the per-call record that was just written successfully.
        post_write_failures: list[tuple[FailureStage, Exception]] = []
        # First, so a later failure on this write is the one last_failure keeps.
        location_error = self._take_location_error()
        if location_error is not None:
            post_write_failures.append(("location", location_error))
        retention_error = self._take_retention_error()
        if retention_error is not None:
            post_write_failures.append(("housekeeping", retention_error))
        index_error = self._append_index(record, filepath)
        if index_error is not None:
            post_write_failures.append(("index", index_error))
        prune_error = self._maybe_prune()
        if prune_error is not None:
            post_write_failures.append(("housekeeping", prune_error))
        return WriteOutcome(path=filepath, post_write_failures=tuple(post_write_failures))

    def _write_with_fallback(self, record: LLMCallRecord) -> Path:
        """Write *record*, moving to the per-user folder once if the default can't hold it.

        A :data:`~llmkit.logging._paths.FALLBACK_ERRNOS` error while creating
        the folder or opening the record's file, on a sink still eligible to
        move, retries the same record once in the per-user folder. Anything
        else, including a failed retry, raises for the caller to report.
        """
        log_dir = self.log_dir
        self._report_location_warning()
        stage = _AttemptStage()
        retry_dir: Path | None = None
        try:
            return self._write_record(record, log_dir, stage)
        except OSError as exc:
            if not stage.at_location or exc.errno not in FALLBACK_ERRNOS:
                raise
            retry_dir = self._fall_back(exc, log_dir)
            if retry_dir is None:
                raise
        self._report_location_warning()
        return self._write_record(record, retry_dir, _AttemptStage())

    def _write_record(self, record: LLMCallRecord, log_dir: Path, stage: _AttemptStage) -> Path:
        """Write *record* under *log_dir* and return its path; raise on any failure.

        Marks *stage* while creating the folder and opening the temporary
        file, the two steps whose failure can mean the folder is unusable.
        """
        stage.at_location = True
        self._ensure_log_dir(log_dir)
        stage.at_location = False
        ts = record.started_at.strftime(FILENAME_TIMESTAMP_FORMAT)
        safe_feature = safe_path_component(record.feature)
        safe_label = safe_path_component(record.label or "unlabeled")

        # Verdict-first order: cheap, high-signal metadata up top; the
        # large ``partial_text``/``response``/``prompt``/``requests`` blobs last
        # (``partial_text`` for truncated, filtered or failed answers,
        # then ``response``, what a debugger usually wants), so the
        # head of the file is the whole story for most reads.
        # The format stamps come first: a reader needs to know which format
        # it holds before it interprets anything else.
        doc: dict[str, Any] = {  # pyright: ignore[reportExplicitAny]  # raw-llm — YAML log body dict
            "format_version": RECORD_FORMAT_VERSION,
            "llmkit_version": _installed_version(),
            "timestamp": record.started_at.isoformat(),
            "feature": record.feature,
            "label": record.label,
            "model": record.model,
            "provider": record.provider,
            "transport": record.transport,
            "schema": record.schema,
            "run_id": record.run_id,
            "process_id": _process_id.get(),
            "call_id": record.call_id,
            "attempt": record.attempt,
            "retry": record.retry,
            "repairs": _repair_count(record.requests),
            "cache_hit": record.cache_hit,
            "source_call_id": record.source_call_id,
            "temperature": record.temperature,
            "max_tokens": record.max_tokens,
            "reasoning_effort": record.reasoning_effort,
            "tools": record.tools,
            "tool_calls": record.tool_calls,
            "usage": record.usage,
            "output_limit": record.output_limit,
            "finish_reason": record.finish_reason,
            "native_finish_reason": record.native_finish_reason,
            "requested_service_tier": record.requested_service_tier,
            "served_service_tier": record.served_service_tier,
            "duration_ms": round(record.duration_ms, 1),
            "queue_wait_ms": (
                round(record.queue_wait_ms, 1) if record.queue_wait_ms is not None else None
            ),
            "first_chunk_ms": (
                round(record.first_chunk_ms, 1) if record.first_chunk_ms is not None else None
            ),
            "approximate_cost": record.approximate_cost,
            "error_type": _error_type(record.error),
            "error": record.error,
            "partial_text": record.partial_text,
            "response": cast("object", record.response),
            "prompt": record.prompt,
            "requests": _written_requests(record.requests),
            # Added after format 1 shipped, so last: a decision call's questions.
            "questions": record.questions,
        }
        header = self._summary_header(record)

        # Exclusive-create (``mode="x"``) so a path collision raises
        # FileExistsError instead of truncating an existing log. The
        # uuid4 suffix makes a collision astronomically unlikely; the
        # bounded loop regenerates it on the off chance one happens, so
        # even then no record is ever overwritten.
        filepath: Path | None = None
        for _attempt in range(MAX_FILENAME_ATTEMPTS):
            candidate = log_dir / f"{ts}_{safe_feature}_{safe_label}_{uuid.uuid4().hex[:8]}.yaml"
            part = candidate.with_name(f".{candidate.name}.part")
            try:
                stage.at_location = True
                with open(part, "x", encoding="utf-8", opener=open_private) as f:
                    stage.at_location = False
                    _ = f.write(header)
                    # LogSafeDumper keeps the file safe_load-able: only
                    # plain YAML tags, never ``!!python/object`` (Enum
                    # members become their .value, anything else SafeDumper
                    # can't represent degrades to str(obj)).
                    yaml.dump(
                        doc,
                        f,
                        Dumper=LogSafeDumper,
                        default_flow_style=False,
                        sort_keys=False,
                        allow_unicode=True,
                        # Never fold a long line: a phrase from a prompt must be
                        # findable with grep in the file as written.
                        width=_NO_FOLDING,
                    )
                published = self._publish_closing_fallback(part, candidate, log_dir)
            except FileExistsError:
                # Suffix collision — regenerate and retry; never overwrite.
                continue
            except Exception:
                # Any mid-write failure (disk full, un-encodable surrogates
                # even on the utf-8 stream, a RecursionError from a deeply
                # nested/cyclic payload, an exotic representer/emitter
                # error) leaves a truncated temporary file behind. Remove
                # it before degrading, then re-raise to the best-effort
                # handler below. Deliberately broad — this sink is
                # best-effort by contract — but never BaseException, so
                # KeyboardInterrupt/SystemExit still propagate (the
                # ``.part`` file is then left for _prune to sweep).
                part.unlink(missing_ok=True)
                raise
            if not published:
                # The final name was taken: drop this copy and retry.
                part.unlink(missing_ok=True)
                continue
            filepath = candidate
            break
        if filepath is None:
            # Exhausted the retry budget without a free name (should be
            # unreachable in practice). Best-effort: skip the write.
            raise OSError(
                f"could not allocate a unique log filename after {MAX_FILENAME_ATTEMPTS} attempts"
            )
        return filepath

    def _apply_transform(
        self, transform: _RecordTransform, record: LLMCallRecord
    ) -> LLMCallRecord | WriteOutcome:
        """Run the ``transform`` hook: the record to write, or the outcome to return.

        Any :class:`Exception` from the hook, and a return that is neither a
        record nor ``None``, is a ``transform`` failure. Its warning carries
        the exception type and where it was raised, never the message or a
        traceback, at every level: both can quote the very data the hook
        exists to keep off disk. ``BaseException`` propagates, as it does
        from the write itself.
        """
        raised: Exception | None = None
        result: LLMCallRecord | None = None
        try:
            result = transform(record)
        except Exception as exc:
            raised = exc
        if raised is not None:
            # Reported only after the except block has ended: a stdlib handler
            # that fails in emit() prints the exception being handled, chained
            # context included, so warning inside the block would print the
            # hook's own message and traceback to stderr after all.
            frames = traceback.extract_tb(raised.__traceback__)
            # frames[0] is this method; the innermost frame is where it was
            # raised. A hook with no Python frame of its own (a builtin that
            # raised) is located by its name instead.
            where = (
                f"{frames[-1].name} ({frames[-1].filename}:{frames[-1].lineno})"
                if len(frames) > 1
                else _callable_name(transform)
            )
            self._warn_transform_failed(
                raised,
                "transform raised %s at %s for %s/%s; the record was not written",
                type(raised).__name__,
                where,
                record.feature,
                record.label,
            )
            return WriteOutcome(path=None, write_error=raised, failure_stage="transform")
        if result is None:
            self._transform_latch.succeeded()
            return WriteOutcome(path=None, skipped=True)
        if not isinstance(result, LLMCallRecord):  # pyright: ignore[reportUnnecessaryIsInstance]  # runtime guard on a user callable's return
            error = _TransformContractError()  # pyright: ignore[reportUnreachable]  # reachable from untyped callables
            self._warn_transform_failed(
                error,
                "transform %s returned %s, not an LLMCallRecord or None, for %s/%s; "
                + "the record was not written",
                _callable_name(transform),
                type(result).__name__,
                record.feature,
                record.label,
            )
            return WriteOutcome(path=None, write_error=error, failure_stage="transform")
        self._transform_latch.succeeded()
        return result

    def _warn_transform_failed(self, exc: Exception, message: str, *args: object) -> None:
        """One WARNING per new failure type, DEBUG for repeats; never ``exc_info``."""
        if self._transform_latch.should_warn(exc):
            _ = report(
                logger,
                logging.WARNING,
                message + " (repeats logged at DEBUG)",
                *args,
                stacklevel=2,
            )
        else:
            _ = report(logger, logging.DEBUG, message, *args, stacklevel=2)

    @staticmethod
    def _summary_header(record: LLMCallRecord) -> str:
        """Build the two-line ``#`` comment that opens each per-call YAML.

        The first line is a single-glance verdict — ``ok``/``ERROR``,
        feature/label, resolved model, schema, duration, approximate cost —
        so ``head -1`` across the directory triages a whole run.

        Every caller-derived field (feature, label, model, schema) is passed
        through :func:`oneline` so a value containing a newline cannot forge
        a second ``# ok | ...`` verdict line and corrupt that triage. The
        second line is the ISO ``started_at`` stamp — machine-built, no
        newlines — plus, when the record carries correlation fields, a
        ``call=<id[:8]> attempt=<n>`` suffix so retries of one logical call
        are joinable from the file heads alone, then ``repairs=<n>`` when the
        attempt re-asked the model about a rejected answer (see
        :func:`_repair_count`), ``cache=hit`` after that when the response
        cache answered the call, and ``retry=<value>`` last when the record
        carries the retry layer's disposition of a failed attempt
        (:attr:`~llmkit.logging.LLMCallRecord.retry`). The first line's shape is
        pinned (``head -1`` tooling greps it); only line 2 gains suffixes.
        """
        status = "ERROR" if record.error else "ok"
        cost = f"${record.approximate_cost:.3g}" if record.approximate_cost is not None else "$?"
        feature = oneline(record.feature)
        label = oneline(record.label or "unlabeled")
        model = oneline(record.model or "?")
        schema = oneline(record.schema)
        correlation = ""
        if record.call_id is not None:
            correlation = f" | call={oneline(record.call_id)[:8]}"
            if record.attempt is not None:
                correlation += f" attempt={record.attempt}"
        repairs = _repair_count(record.requests)
        if repairs:
            correlation += f"{'' if correlation else ' |'} repairs={repairs}"
        if record.cache_hit:
            correlation += " cache=hit"
        if record.retry is not None:
            correlation += f"{'' if correlation else ' |'} retry={oneline(record.retry)}"
        return (
            f"# {status} | {feature}/{label} | "
            f"{model} | {schema} | "
            f"{round(record.duration_ms)}ms | {cost}\n"
            f"# {record.started_at.isoformat()}{correlation}\n\n"
        )

    def _append_index(self, record: LLMCallRecord, filepath: Path) -> Exception | None:
        """Append one compact JSON line for *record* to ``index.jsonl``.

        Best-effort: *any* :class:`Exception` is swallowed with a warning
        (an ordinary failure does not break the call) and returned so the
        caller can report it; ``None`` means the line was appended. The
        dataclass doesn't enforce its field types, so a directly-constructed record can make
        ``json.dumps`` raise ``TypeError``/``ValueError`` (or ``round`` raise
        on a non-numeric ``duration_ms``) — those must not escape here, where
        they would discard the per-call YAML path that was already written.
        A single ``write`` of a sub-4KB line under ``O_APPEND`` is atomic on
        POSIX, so concurrent calls don't interleave lines. Windows appends by
        seeking to the end and then writing, so processes sharing a directory
        can overwrite each other's lines there (measured: one line in 240
        lost, a blank line left in its place).

        The line carries only the cross-call triage fields, ``cache_hit`` and a
        stream's ``first_chunk_ms``, the served service tier and ``transport``
        (a fake's records stay filterable) among them;
        request-shaping knobs (temperature, max_tokens, reasoning_effort) and
        ``source_call_id`` are deliberately omitted to keep the index compact —
        they live in the per-call YAML. The requested service tier is the one
        request setting the line carries, as the comparison key for the served
        tier.
        """
        try:
            line: dict[str, str | float | bool | None] = {
                "file": filepath.name,
                "timestamp": record.started_at.isoformat(),
                "feature": record.feature,
                "label": record.label,
                "model": record.model,
                "provider": record.provider,
                "schema": record.schema,
                "run_id": record.run_id,
                "call_id": record.call_id,
                "attempt": record.attempt,
                "cache_hit": record.cache_hit,
                "duration_ms": round(record.duration_ms, 1),
                "queue_wait_ms": (
                    round(record.queue_wait_ms, 1) if record.queue_wait_ms is not None else None
                ),
                "first_chunk_ms": (
                    round(record.first_chunk_ms, 1) if record.first_chunk_ms is not None else None
                ),
                "approximate_cost": record.approximate_cost,
                # Bounded: the YAML body keeps the whole text.
                "error": _index_error(record.error),
                "requested_service_tier": record.requested_service_tier,
                "served_service_tier": record.served_service_tier,
                "repairs": _repair_count(record.requests),
                "error_type": _error_type(record.error),
                # Flat copies of the YAML's usage counts, so a token sum is one
                # scan of the index.
                "prompt_tokens": _usage_count(record.usage, "prompt_tokens"),
                "completion_tokens": _usage_count(record.usage, "completion_tokens"),
                "total_tokens": _usage_count(record.usage, "total_tokens"),
                "process_id": _process_id.get(),
                "transport": record.transport,
                # After every key older readers know: the format stamps the
                # YAML body also carries, identical values.
                "format_version": RECORD_FORMAT_VERSION,
                "llmkit_version": _installed_version(),
                # New keys are appended after the stamps, never inserted.
                "retry": record.retry,
            }
            # Serialize before opening so a serialization failure can't even
            # create/touch the index file. A lone surrogate (only ever inside a
            # JSON string) is written as its ``\udXXX`` JSON escape rather
            # than failing the encode and losing the line.
            payload = (
                (json.dumps(line, ensure_ascii=False) + "\n")
                .encode("utf-8", errors="backslashreplace")
                .decode("utf-8")
            )
            # Beside the record it indexes, which a concurrent fallback may
            # have left in a different folder from the sink's current one.
            with open(
                filepath.parent / INDEX_FILENAME, "a", encoding="utf-8", opener=open_private
            ) as f:
                _ = f.write(payload)
        except Exception as exc:
            if self._index_latch.should_warn(exc):
                _ = report(
                    logger,
                    logging.WARNING,
                    "Failed to append LLM log index for %s/%s (repeats logged at DEBUG)",
                    record.feature,
                    record.label,
                    exc_info=True,
                )
            else:
                _ = report(
                    logger,
                    logging.DEBUG,
                    "Failed to append LLM log index for %s/%s",
                    record.feature,
                    record.label,
                    exc_info=True,
                )
            return exc
        self._index_latch.succeeded()
        return None

    def write_drop_markers(self, folder: Path, losses: Mapping[str, int]) -> Exception | None:
        """Append one marker line per loss reason to *folder*'s ``index.jsonl``.

        A marker says that ``dropped`` records were lost for ``reason`` before
        any sink write, so a reader of the folder knows it is incomplete. It
        has no ``file`` key, which is how a reader tells it from an attempt's
        line, and carries no record payload: only the count, the reason, the
        write time as ``timestamp`` (so retention ages it like a call), the
        process id and the two format stamps.

        The registry calls this right after a successful write, with the
        folder that record landed in, and only when losses are pending; a
        folder with no losses never gets a marker. Every line goes out in one
        ``write``, so the reasons are recorded together or not at all. Like
        :meth:`_append_index`, any :class:`Exception` is swallowed with the
        index latch's warning and returned, so the registry can keep the
        counts for the next write.
        """
        try:
            timestamp = datetime.now(UTC).isoformat()
            lines: list[str] = []
            for reason, count in losses.items():
                marker: dict[str, str | int | None] = {
                    "dropped": count,
                    "reason": reason,
                    "timestamp": timestamp,
                    "process_id": _process_id.get(),
                    "format_version": RECORD_FORMAT_VERSION,
                    "llmkit_version": _installed_version(),
                }
                lines.append(json.dumps(marker, ensure_ascii=False) + "\n")
            payload = "".join(lines)
            with open(folder / INDEX_FILENAME, "a", encoding="utf-8", opener=open_private) as f:
                _ = f.write(payload)
        except Exception as exc:
            level = logging.WARNING if self._index_latch.should_warn(exc) else logging.DEBUG
            _ = report(
                logger,
                level,
                "Failed to append the LLM log index's lost-record marker in %s",
                folder,
                exc_info=True,
            )
            return exc
        self._index_latch.succeeded()
        return None

    def _maybe_prune(self) -> Exception | None:
        """Run retention housekeeping, throttled to once per hour per sink.

        Called from the write path (so a long-running service is bounded, not
        just a restarting one) but rate-limited to a monotonic-clock check so
        the steady-state per-write cost is nil. Best-effort like everything
        else here: a prune failure warns (latched), never breaks the call, and
        is returned so the caller can report it; ``None`` means no failure.
        """
        if self.retention_days is None and self.max_index_bytes is None:
            return None
        now = time.monotonic()
        if self._last_prune is not None and now - self._last_prune < _PRUNE_INTERVAL_SECONDS:
            return None
        self._last_prune = now
        try:
            self._prune()
        except Exception as exc:
            if self._prune_latch.should_warn(exc):
                _ = report(
                    logger,
                    logging.WARNING,
                    "Failed to prune LLM log dir %s (further identical failures logged at DEBUG)",
                    self.log_dir,
                    exc_info=True,
                )
            else:
                _ = report(
                    logger,
                    logging.DEBUG,
                    "Failed to prune LLM log dir %s",
                    self.log_dir,
                    exc_info=True,
                )
            return exc
        self._prune_latch.succeeded()
        return None

    def _prune(self) -> None:
        """Apply the retention policy: age out YAMLs, rotate an old or oversized index.

        Age pruning covers only names llmkit generates
        (:func:`~llmkit.logging._paths.is_prunable_name`): per-call
        ``{timestamp}_{feature}_{label}_{uuid8}.yaml`` records, rotated
        ``index-{timestamp}.jsonl`` generations and the hidden
        ``.{record}.part`` temporary files a write cut short left behind (a
        fresh one may be a write in progress, so only the retention cutoff
        removes it), keyed on file mtime so tests (and operators) can reason
        about it with ``touch``. Every other file in ``log_dir`` is left
        alone, whatever its extension — ``docker-compose.yaml`` and
        ``index-notes.jsonl`` included — and so is the active
        ``index.jsonl``. A foreign file whose whole name has the generated
        shape is indistinguishable and is swept like one of llmkit's own.
        Rotation renames the active index with :func:`os.replace` — atomic on
        POSIX, and a concurrent writer holding the old file descriptor simply
        finishes its ``O_APPEND`` line into the rotated file, so no index line
        is ever torn or lost. Windows refuses the rename while another handle
        has the index open: that pass reports a ``PermissionError`` as a
        housekeeping failure, the index keeps every line, and the next pass
        tries again. A file vanishing mid-scan (a concurrent prune, a
        manual cleanup) is skipped, not an error, and so is an index another
        process rotated between the rotation check and the rename.
        """
        now = time.time()
        days = self.retention_days
        if days is not None:
            cutoff = now - days * 86400
            try:
                entries = list(self.log_dir.iterdir())
            except OSError:
                # An unreadable or vanished directory has nothing to age out,
                # exactly as the directory globs this scan replaced behaved.
                entries = []
            for stale in entries:
                if not is_prunable_name(stale.name):
                    continue
                try:
                    if stale.stat().st_mtime < cutoff:
                        stale.unlink(missing_ok=True)
                except OSError:
                    continue
        index = self.log_dir / INDEX_FILENAME
        with contextlib.suppress(FileNotFoundError):
            info = index.stat()
            # A directory here already failed the append. Never scan a pipe or device.
            if not stat.S_ISREG(info.st_mode):
                return
            oversized = self.max_index_bytes is not None and info.st_size > self.max_index_bytes
            if oversized or (days is not None and _index_has_old_call(index, now - 86400)):
                _rotate_index(index, now)


def implicit_default_sink(log_dir: Path | None = None) -> LocalYamlLogSink:
    """The registry's import-time default sink, whose notice names ``LLMKIT_LOG``.

    Internal: :mod:`llmkit.logging.registry` builds its default with this, and
    tests rebuild that state with a directory of their own.
    """
    sink = LocalYamlLogSink(log_dir)
    sink._env_switch_applies = True  # pyright: ignore[reportPrivateUsage]  # the module that owns the class
    return sink


def fork_locks(sink: LocalYamlLogSink) -> tuple[threading.Lock, threading.Lock]:
    """*sink*'s retention and location locks, for the logging fork hooks.

    Internal: each is held only to resolve or update a few related settings,
    never while host code runs, so the hooks can hold both across ``fork``
    and a child never inherits a half-applied retention or folder choice.
    """
    return (
        sink._retention_lock,  # pyright: ignore[reportPrivateUsage]  # the module that owns the class
        sink._location_lock,  # pyright: ignore[reportPrivateUsage]  # the module that owns the class
    )


def reset_after_fork(sink: LocalYamlLogSink) -> None:
    """Give a forked child's copy of *sink* unheld retention and location locks.

    Internal: the logging fork hook calls this for the installed built-in
    sink, between ``fork`` and the child's first line of code, where the
    child's copies would otherwise stay held forever. Takes no lock and
    cannot raise.
    """
    sink._retention_lock = threading.Lock()  # pyright: ignore[reportPrivateUsage]  # the module that owns the class
    sink._location_lock = threading.Lock()  # pyright: ignore[reportPrivateUsage]  # the module that owns the class
