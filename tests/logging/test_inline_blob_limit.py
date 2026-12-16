"""``LocalYamlLogSink(max_inline_blob_bytes=...)``: large inline files become markers.

Off by default, the sink writes every inline ``data:`` URL whole, byte for
byte as before. Turned on, every string in ``prompt``, ``response``,
``tool_calls`` and each ``requests[].messages`` that is wholly a base64
``data:`` URL decoding to more than the limit is written as
``data:<media type>;llmkit-elided,bytes=<n>,sha256=<hex>``. Pinned here: the
off path is unchanged, every copy is replaced and its marker is exact, the
size boundary, what is kept (malformed URLs, markers, raw base64, embedded
URLs, the free-text and settings fields), that neither the caller's record nor
the one a ``transform`` receives is changed, the order with ``transform``,
construction-time validation, cycles and off-shape ``requests``, and the size
of a record holding a 1 MB image.
"""

from __future__ import annotations

import base64
import binascii
import copy
import dataclasses
import hashlib
import os
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
import yaml

from llmkit import (
    LLMCallRecord,
    LocalYamlLogSink,
    capture_llm_records,
    configure_llm_logging,
    flush_llm_logs,
    get_logging_health,
    text_llm_call_sync,
)
from llmkit.logging import _blobs
from llmkit.logging._blobs import blob_marker, elide_blobs
from tests._support import make_record

LIMIT = 1024


@pytest.fixture(autouse=True)
def _reset_sink() -> Iterator[None]:
    try:
        yield
    finally:
        configure_llm_logging(None)


def _payload(size: int, seed: int = 0) -> bytes:
    """*size* deterministic, non-repeating bytes."""
    out = bytearray()
    counter = 0
    while len(out) < size:
        out += hashlib.sha256(f"{seed}:{counter}".encode()).digest()
        counter += 1
    return bytes(out[:size])


def _url(data: bytes, media_type: str = "image/png") -> str:
    return f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"


def _marker(data: bytes, media_type: str = "image/png") -> str:
    digest = hashlib.sha256(data).hexdigest()
    return f"data:{media_type};llmkit-elided,bytes={len(data)},sha256={digest}"


def _image_part(url: str) -> dict[str, object]:
    return {"type": "image_url", "image_url": {"url": url}}


def _messages(url: str) -> list[dict[str, object]]:
    return [
        {"role": "system", "content": "Describe images."},
        {"role": "user", "content": [{"type": "text", "text": "What is this?"}, _image_part(url)]},
    ]


def _request(messages: object) -> dict[str, object]:
    return {
        "messages": messages,
        "tools": [],
        "repair": False,
        "settings": {"temperature": 0.0},
    }


def _image_record(url: str, **overrides: object) -> LLMCallRecord:
    """A record shaped as a managed multimodal call writes it: two copies of *url*."""
    fields: dict[str, object] = {
        "prompt": _messages(url),
        "requests": [_request(_messages(url))],
    }
    fields.update(overrides)
    return make_record(**fields)


def _write(sink: LocalYamlLogSink, record: LLMCallRecord) -> Path:
    path = sink.write_returning_path(record)
    assert path is not None
    return path


def _body(path: Path) -> dict[str, object]:
    return cast("dict[str, object]", yaml.safe_load(path.read_text(encoding="utf-8")))


def _prompt_url(body: dict[str, object]) -> object:
    prompt = cast("list[dict[str, list[dict[str, dict[str, object]]]]]", body["prompt"])
    return prompt[1]["content"][1]["image_url"]["url"]


def _request_url(body: dict[str, object], index: int = 0) -> object:
    requests = cast("list[dict[str, object]]", body["requests"])
    messages = cast(
        "list[dict[str, list[dict[str, dict[str, object]]]]]", requests[index]["messages"]
    )
    return messages[1]["content"][1]["image_url"]["url"]


# --- off by default ----------------------------------------------------------------


def test_off_by_default_writes_the_same_bytes_as_a_sink_without_the_argument(
    tmp_path: Path,
) -> None:
    url = _url(_payload(4 * LIMIT))
    record = _image_record(url)

    plain = _write(LocalYamlLogSink(tmp_path / "plain"), record)
    explicit = _write(LocalYamlLogSink(tmp_path / "none", max_inline_blob_bytes=None), record)

    text = plain.read_text(encoding="utf-8")
    assert explicit.read_text(encoding="utf-8") == text
    assert text.count(url) == 2
    body = _body(plain)
    assert _prompt_url(body) == url
    assert _request_url(body) == url


def test_off_does_not_walk_the_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _must_not_run(_record: LLMCallRecord, _limit: int) -> LLMCallRecord:
        raise AssertionError("the walk ran with the policy off")

    monkeypatch.setattr("llmkit.logging.local_yaml.elide_blobs", _must_not_run)

    _ = _write(LocalYamlLogSink(tmp_path), _image_record(_url(_payload(4 * LIMIT))))


# --- on: every copy replaced, marker exact -----------------------------------------


def test_every_copy_in_every_walked_field_is_replaced_by_an_exact_marker(tmp_path: Path) -> None:
    image = _payload(4 * LIMIT, seed=1)
    pdf = _payload(3 * LIMIT, seed=2)
    image_url = _url(image)
    pdf_url = _url(pdf, "application/pdf")
    record = _image_record(
        image_url,
        requests=[
            _request(_messages(image_url)),
            {**_request(_messages(image_url)), "repair": True},
        ],
        response={"attachment": pdf_url, "items": [pdf_url]},
        tool_calls=[{"id": "c1", "name": "save", "arguments": {"file": image_url}}],
    )

    path = _write(LocalYamlLogSink(tmp_path, max_inline_blob_bytes=LIMIT), record)

    text = path.read_text(encoding="utf-8")
    assert ";base64," not in text
    body = _body(path)
    expected_image = (
        f"data:image/png;llmkit-elided,bytes={len(image)},"
        + f"sha256={hashlib.sha256(image).hexdigest()}"
    )
    assert _prompt_url(body) == expected_image
    assert _request_url(body, 0) == expected_image
    assert _request_url(body, 1) == expected_image
    assert body["response"] == {
        "attachment": _marker(pdf, "application/pdf"),
        "items": [_marker(pdf, "application/pdf")],
    }
    tool_calls = cast("list[dict[str, dict[str, object]]]", body["tool_calls"])
    assert tool_calls[0]["arguments"]["file"] == expected_image


def test_the_marker_copies_the_media_type_and_its_parameters_as_they_are() -> None:
    data = _payload(LIMIT + 1)
    for media_type in ("image/png", "", "text/plain;charset=utf-8", "image/svg+xml;name=a.svg"):
        assert blob_marker(_url(data, media_type), LIMIT) == _marker(data, media_type)


def test_a_bare_string_prompt_that_is_a_data_url_is_replaced(tmp_path: Path) -> None:
    data = _payload(2 * LIMIT)
    path = _write(
        LocalYamlLogSink(tmp_path, max_inline_blob_bytes=LIMIT), make_record(prompt=_url(data))
    )
    assert _body(path)["prompt"] == _marker(data)


# --- the size boundary -------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "elided"),
    [(LIMIT - 1, False), (LIMIT, False), (LIMIT + 1, True), (LIMIT + 2, True)],
    ids=["just-under", "equal", "just-over", "two-over"],
)
def test_only_a_payload_over_the_limit_is_replaced(tmp_path: Path, size: int, elided: bool) -> None:
    data = _payload(size)
    url = _url(data)
    record = _image_record(url, response="plain answer", tool_calls=[{"name": "t"}])

    path = _write(LocalYamlLogSink(tmp_path, max_inline_blob_bytes=LIMIT), record)

    body = _body(path)
    expected = _marker(data) if elided else url
    assert _prompt_url(body) == expected
    assert _request_url(body) == expected
    # Everything that is not a qualifying URL is written as it was.
    reference = _body(_write(LocalYamlLogSink(tmp_path / "off"), record))
    for key in ("prompt", "requests"):
        assert str(body[key]).replace(expected, url) == str(reference[key])
    for key in ("response", "tool_calls", "error", "partial_text", "tools", "feature", "label"):
        assert body[key] == reference[key]


@pytest.mark.parametrize("size", [1, LIMIT - 3, LIMIT - 2, LIMIT - 1, LIMIT])
def test_a_payload_too_short_to_qualify_is_not_decoded(
    monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    def _no_decode(*_args: object, **_kwargs: object) -> bytes:
        raise AssertionError("decoded a payload that cannot exceed the limit")

    monkeypatch.setattr(binascii, "a2b_base64", _no_decode)
    # Sizes with no, one and two padding characters, all at or under the limit.
    assert blob_marker(_url(_payload(size)), LIMIT) is None


# --- what is kept ------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "data:image/png;base64" + "A" * (4 * LIMIT),  # no comma
        "data:image/png;base64," + "!" * (4 * LIMIT),  # not base64
        "data:image/png;base64," + "A" * (4 * LIMIT + 1),  # bad length / padding
        "data:image/png;base64," + "é" * (4 * LIMIT),  # not ASCII
        "data:image/png;base64," + "QUFB\n" * (2 * LIMIT),  # whitespace fails validate mode
        "data:text/plain," + "a" * (4 * LIMIT),  # not base64-encoded
        "data:text/plain;charset=utf-8," + "a" * (4 * LIMIT),
        "DATA:image/png;base64," + base64.b64encode(_payload(4 * LIMIT)).decode(),  # case
    ],
    ids=[
        "no-comma",
        "bad-alphabet",
        "bad-padding",
        "non-ascii",
        "whitespace",
        "plain-data-url",
        "plain-with-params",
        "uppercase-scheme",
    ],
)
def test_a_malformed_or_non_base64_data_url_is_kept_and_the_write_succeeds(
    tmp_path: Path, value: str
) -> None:
    sink = LocalYamlLogSink(tmp_path, max_inline_blob_bytes=1)
    path = _write(sink, _image_record(value))

    body = _body(path)
    assert _prompt_url(body) == value
    assert _request_url(body) == value
    assert get_logging_health().failed == 0


def test_a_marker_is_never_elided_again(tmp_path: Path) -> None:
    marker = _marker(_payload(4 * LIMIT))
    path = _write(LocalYamlLogSink(tmp_path, max_inline_blob_bytes=1), _image_record(marker))
    assert _prompt_url(_body(path)) == marker
    assert blob_marker(marker, 1) is None


def test_raw_base64_and_embedded_urls_are_kept(tmp_path: Path) -> None:
    raw = base64.b64encode(_payload(4 * LIMIT)).decode("ascii")
    embedded = f"see {_url(_payload(4 * LIMIT))} here"
    audio = {"type": "input_audio", "input_audio": {"data": raw, "format": "wav"}}
    prompt = [{"role": "user", "content": [audio, {"type": "text", "text": embedded}]}]

    path = _write(
        LocalYamlLogSink(tmp_path, max_inline_blob_bytes=1),
        make_record(prompt=prompt, requests=[_request(copy.deepcopy(prompt))]),
    )

    body = _body(path)
    assert body["prompt"] == prompt
    requests = cast("list[dict[str, object]]", body["requests"])
    assert requests[0]["messages"] == prompt


def test_the_free_text_tool_and_settings_fields_are_not_walked(tmp_path: Path) -> None:
    url = _url(_payload(4 * LIMIT))
    tools = [{"type": "function", "function": {"name": "f", "description": url}}]
    record = make_record(
        prompt="hi",
        error=url,
        partial_text=url,
        tools=tools,
        requests=[{"messages": [], "tools": tools, "repair": False, "settings": {"x": url}}],
    )

    path = _write(LocalYamlLogSink(tmp_path, max_inline_blob_bytes=1), record)

    body = _body(path)
    assert (body["error"], body["partial_text"], body["tools"]) == (url, url, tools)
    requests = cast("list[dict[str, object]]", body["requests"])
    assert (requests[0]["tools"], requests[0]["settings"]) == (tools, {"x": url})


# --- the input record is never changed ---------------------------------------------


def test_a_direct_write_leaves_the_callers_record_unchanged(tmp_path: Path) -> None:
    url = _url(_payload(4 * LIMIT))
    record = _image_record(url, response={"file": url}, tool_calls=[{"arguments": {"f": url}}])
    before = copy.deepcopy(record)
    containers = (
        record.prompt,
        record.requests,
        cast("object", record.response),
        record.tool_calls,
    )

    _ = _write(LocalYamlLogSink(tmp_path, max_inline_blob_bytes=LIMIT), record)

    assert record == before
    after = (record.prompt, record.requests, cast("object", record.response), record.tool_calls)
    assert all(a is b for a, b in zip(after, containers, strict=True))


def test_a_managed_call_captures_the_original_bytes_and_writes_markers(tmp_path: Path) -> None:
    from llmkit.testing import Reply, install

    data = _payload(4 * LIMIT)
    url = _url(data)
    configure_llm_logging(LocalYamlLogSink(tmp_path, max_inline_blob_bytes=LIMIT))

    with install(lambda _: Reply.text("a picture")), capture_llm_records() as captured:
        answer = text_llm_call_sync(_messages(url), feature="vision", label="describe")  # pyright: ignore[reportArgumentType]  # test-data — plain dict messages
    assert flush_llm_logs(timeout=10)

    assert answer == "a picture"
    [record] = captured
    assert str(record.prompt).count(url) == 1
    assert str(record.requests).count(url) == 1
    [path] = sorted(tmp_path.glob("*.yaml"))
    body = _body(path)
    assert _prompt_url(body) == _marker(data)
    assert _request_url(body) == _marker(data)
    assert url not in path.read_text(encoding="utf-8")
    assert get_logging_health().written == 1


# --- composition with transform ----------------------------------------------------


def test_the_transform_sees_the_original_and_the_limit_applies_to_its_result(
    tmp_path: Path,
) -> None:
    original = _payload(4 * LIMIT, seed=3)
    added = _payload(5 * LIMIT, seed=4)
    seen: list[LLMCallRecord] = []

    def _transform(record: LLMCallRecord) -> LLMCallRecord:
        seen.append(record)
        return dataclasses.replace(record, response=_url(added, "image/jpeg"), label="tx")

    record = _image_record(_url(original))
    path = _write(
        LocalYamlLogSink(tmp_path, transform=_transform, max_inline_blob_bytes=LIMIT), record
    )

    [received] = seen
    assert received is record
    assert _prompt_url(cast("dict[str, object]", {"prompt": received.prompt})) == _url(original)
    body = _body(path)
    assert body["label"] == "tx"
    assert _prompt_url(body) == _marker(original)
    assert body["response"] == _marker(added, "image/jpeg")


def test_a_transform_skip_still_skips_with_the_limit_on(tmp_path: Path) -> None:
    sink = LocalYamlLogSink(tmp_path, transform=lambda _r: None, max_inline_blob_bytes=LIMIT)
    assert sink.write_returning_path(_image_record(_url(_payload(4 * LIMIT)))) is None
    assert list(tmp_path.glob("*.yaml")) == []


_RESHAPED_REQUESTS: list[tuple[object, object]] = [
    ("rewritten", "rewritten"),
    (None, None),
    # Only a list's mapping entries gain the ``outcome`` key every written
    # entry carries; the rest of the shape is written as it came.
    (
        ["entry", 3, {"no": "messages"}, {"messages": "flat string"}],
        [
            "entry",
            3,
            {"no": "messages", "outcome": None},
            {"messages": "flat string", "outcome": None},
        ],
    ),
    (({"messages": []},), [{"messages": []}]),
]


@pytest.mark.parametrize(
    ("requests", "expected"),
    _RESHAPED_REQUESTS,
    ids=["string", "none", "mixed-list", "tuple"],
)
def test_requests_in_another_shape_from_a_transform_keep_their_shape(
    tmp_path: Path, requests: object, expected: object
) -> None:
    def _reshape(record: LLMCallRecord) -> LLMCallRecord:
        return dataclasses.replace(record, requests=requests)

    path = _write(
        LocalYamlLogSink(tmp_path, transform=_reshape, max_inline_blob_bytes=1),
        _image_record(_url(_payload(4 * LIMIT))),
    )

    body = _body(path)
    assert body["requests"] == expected
    assert get_logging_health().failed == 0


# --- validation --------------------------------------------------------------------


@pytest.mark.parametrize("value", [0, -1, 1.5, True, False, "1024"])
def test_an_invalid_limit_is_rejected_at_construction(tmp_path: Path, value: object) -> None:
    with pytest.raises(ValueError, match="max_inline_blob_bytes must be an integer >= 1 or None"):
        _ = LocalYamlLogSink(tmp_path, max_inline_blob_bytes=value)  # pyright: ignore[reportArgumentType]  # test-data — invalid on purpose
    assert not tmp_path.joinpath("README.md").exists()


def test_the_limit_has_no_public_attribute(tmp_path: Path) -> None:
    sink = LocalYamlLogSink(tmp_path, max_inline_blob_bytes=LIMIT)
    assert not hasattr(sink, "max_inline_blob_bytes")


# --- walk mechanics ----------------------------------------------------------------


def test_a_cyclic_prompt_is_still_written_with_the_limit_on(tmp_path: Path) -> None:
    data = _payload(2 * LIMIT)
    cyclic: dict[str, object] = {"role": "user", "content": [_image_part(_url(data))]}
    cyclic["self"] = cyclic
    loop: list[object] = []
    loop.append((loop, _url(data)))

    path = _write(
        LocalYamlLogSink(tmp_path, max_inline_blob_bytes=LIMIT),
        make_record(prompt=[cyclic], response=loop),
    )

    text = path.read_text(encoding="utf-8")
    assert "&id" in text
    assert _marker(data) in text
    assert ";base64," not in text


def test_a_part_shared_by_prompt_and_requests_stays_shared_and_is_judged_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    judge = _blobs.blob_marker

    def _counting(value: str, limit: int) -> str | None:
        calls.append(len(value))
        return judge(value, limit)

    monkeypatch.setattr(_blobs, "blob_marker", _counting)
    data = _payload(4 * LIMIT)
    part = _image_part(_url(data))
    prompt = [{"role": "user", "content": [part]}]
    # A second, equal but distinct copy of the URL, as a request snapshot holds it.
    record = make_record(
        prompt=prompt,
        requests=[_request([{"role": "user", "content": [part]}]), _request(_messages(_url(data)))],
    )

    result = elide_blobs(record, LIMIT)

    new_prompt = cast("list[dict[str, list[object]]]", result.prompt)
    first_request = cast("list[dict[str, list[object]]]", result.requests[0]["messages"])
    assert new_prompt[0]["content"][0] is first_request[0]["content"][0]
    assert new_prompt[0]["content"][0] is not part
    # Each distinct string judged once: the URL, "user", "image_url", the text parts.
    assert calls.count(len(_url(data))) == 1


def test_a_record_with_a_one_megabyte_image_shrinks_below_ten_kilobytes(tmp_path: Path) -> None:
    image = os.urandom(2**20)
    record = _image_record(_url(image))

    path = _write(LocalYamlLogSink(tmp_path, max_inline_blob_bytes=64 * 1024), record)

    size = path.stat().st_size
    assert size < 10 * 1024, size
    assert path.read_text(encoding="utf-8").count(_marker(image)) == 2
