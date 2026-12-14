"""The default sink's opt-in blob limit: large inline ``data:`` URLs become markers.

``LocalYamlLogSink(max_inline_blob_bytes=...)`` calls :func:`elide_blobs` on
each record just before it is written, after any ``transform``. A string that
is, in its entirety, a base64 ``data:`` URL whose decoded payload is larger
than the limit is replaced by a marker in the same place::

    data:<media type>;llmkit-elided,bytes=<decoded length>,sha256=<lowercase hex>

The marker keeps the ``data:<media type>`` prefix, so a content part keeps its
shape, and its header ends in ``;llmkit-elided`` rather than ``;base64``, so a
marker never qualifies for elision again. ``bytes`` and ``sha256`` describe the
decoded original, which lets a reader match a marker to the file it replaced.

Only the fields that hold message data are walked: ``prompt``, ``response``,
``tool_calls`` and the ``messages`` of each ``requests`` entry. ``error``,
``partial_text``, ``tools`` and ``requests[].settings`` are left alone, and so
are raw base64 without a ``data:`` prefix, a ``data:`` URL inside a longer
string, and a ``data:`` URL that is not base64 or does not decode.

The walk builds a new record and never changes the one it is given: on a
direct write that object is the one ``capture_llm_records()`` returns.
"""

from __future__ import annotations

import base64
import hashlib
from dataclasses import replace
from typing import cast

from llmkit.logging.record import LLMCallRecord

_DATA = "data:"
_BASE64 = ";base64"

#: What ends a marker's header, in place of ``;base64``.
ELIDED = ";llmkit-elided"


def blob_marker(value: str, limit: int) -> str | None:
    """The marker that replaces *value*, or ``None`` when *value* is kept.

    *value* qualifies when it starts with ``data:``, has a comma, its header
    (the text before the first comma) ends with ``;base64``, the payload after
    the comma decodes with :func:`base64.b64decode` in ``validate`` mode, and
    the decoded payload is longer than *limit* bytes. A payload exactly at the
    limit is kept. A payload too short to decode past the limit is skipped
    without decoding.
    """
    if not value.startswith(_DATA):
        return None
    header, comma, payload = value.partition(",")
    if not comma or not header.endswith(_BASE64):
        return None
    # Valid base64 decodes to three bytes per four characters, less one byte
    # per trailing "=". Anything that bound keeps at or under the limit is kept
    # whether it decodes or not, so it is not decoded at all.
    padding = 2 if payload.endswith("==") else 1 if payload.endswith("=") else 0
    if len(payload) * 3 // 4 - padding <= limit:
        return None
    try:
        raw = base64.b64decode(payload, validate=True)
    except ValueError:
        # binascii.Error (bad characters or padding) is a ValueError, and so
        # is the error a non-ASCII payload raises.
        return None
    if len(raw) <= limit:
        return None
    media_type = header[len(_DATA) : -len(_BASE64)]
    digest = hashlib.sha256(raw).hexdigest()
    return f"{_DATA}{media_type}{ELIDED},bytes={len(raw)},sha256={digest}"


class _Elider:
    """One record's walk: a container memo and a marker memo, shared by every field.

    Exact ``list``, ``dict`` and ``tuple`` containers are rebuilt, as
    ``_snapshot`` in ``_delivery`` rebuilds them, with an id-keyed memo so a
    shared part stays shared and a cyclic one stays cyclic instead of
    recursing forever. Dict keys and every other object are kept by reference.
    """

    def __init__(self, limit: int) -> None:
        self._limit: int = limit
        self._memo: dict[int, object] = {}
        # Each distinct string judged once per record: the same image in the
        # prompt and in every request is decoded and hashed one time.
        self._markers: dict[str, str | None] = {}

    def walk(self, value: object) -> object:
        if isinstance(value, str):
            return self._string(value)
        identity = id(value)
        if identity in self._memo:
            return self._memo[identity]
        if type(value) is list:
            result: list[object] = []
            self._memo[identity] = result
            result.extend(self.walk(item) for item in cast("list[object]", value))
            return result
        if type(value) is dict:
            mapping: dict[object, object] = {}
            self._memo[identity] = mapping
            for key, item in cast("dict[object, object]", value).items():
                mapping[key] = self.walk(item)
            return mapping
        if type(value) is tuple:
            items = [self.walk(item) for item in cast("tuple[object, ...]", value)]
            # A cycle through a list inside this tuple may have finished it.
            if identity in self._memo:
                return self._memo[identity]
            result_tuple = tuple(items)
            self._memo[identity] = result_tuple
            return result_tuple
        return value

    def requests(self, requests: object) -> object:
        """A new ``requests`` list in which only each entry's ``messages`` is walked.

        A ``transform`` may return ``requests`` in another shape, and the sink
        writes such a record. Whatever is not a list of mappings with
        ``messages`` passes through unchanged.
        """
        if type(requests) is not list:
            return requests
        rebuilt: list[object] = []
        for entry in cast("list[object]", requests):
            mapping = cast("dict[object, object]", entry) if type(entry) is dict else None
            if mapping is not None and "messages" in mapping:
                snapshot = dict(mapping)
                snapshot["messages"] = self.walk(snapshot["messages"])
                rebuilt.append(snapshot)
            else:
                rebuilt.append(cast("object", entry))
        return rebuilt

    def _string(self, value: str) -> str:
        if value in self._markers:
            marker = self._markers[value]
        else:
            marker = self._markers[value] = blob_marker(value, self._limit)
        return value if marker is None else marker


def elide_blobs(record: LLMCallRecord, limit: int) -> LLMCallRecord:
    """A copy of *record* with every qualifying ``data:`` URL replaced by its marker.

    Walks ``prompt``, ``response``, ``tool_calls`` and each
    ``requests[].messages``; see the module docstring for what qualifies and
    what is kept. *record* itself is never changed.
    """
    elider = _Elider(limit)
    changes: dict[str, object] = {
        "prompt": elider.walk(record.prompt),
        "response": elider.walk(cast("object", record.response)),
        "tool_calls": elider.walk(record.tool_calls),
        "requests": elider.requests(record.requests),
    }
    return replace(record, **changes)
