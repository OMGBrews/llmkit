"""Each structured repair round's outcome on its ``requests`` entry.

A structured call's in-call schema repair sends a rejected answer back with
its validation errors and asks again. Every entry whose answer reached the
schema check carries ``outcome``: ``accepted``, or ``rejected`` with that
round's own errors as ``loc``/``msg``/``type`` items, so a reader need not
parse the next entry's re-ask wording. Every other entry, on every lane, is
written with ``outcome: null``.

The counts compared with library ``8dcb5e0`` (the commit before outcomes were
recorded) were measured there on 2026-12-16 with these same calls: a repaired
call's validator ran 3 times and a clean call's twice, and the distinctive
rejected answer appeared twice in a repaired call's file and once in an
exhausted one. Where pydantic itself names a value or key from the answer in
``msg`` or ``loc`` (a union tag, a forbidden extra key), that fragment was
already in the file there (3 times repaired, twice exhausted, for the tag;
twice either way for the key), and each rejected outcome adds exactly one copy.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import ClassVar, Literal, cast, final
from unittest.mock import MagicMock, patch

import instructor
import pytest
from litellm import exceptions as litellm_errors
from litellm.types.utils import ModelResponse
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from llmkit import (
    NO_RETRY,
    ContentFilterError,
    LLMCallRecord,
    LocalYamlLogSink,
    OutcomeErrorItem,
    RequestOutcome,
    RequestSnapshot,
    ResultValidationError,
    StructuredOutputError,
    capture_llm_records,
)
from llmkit import calls as llm_calls
from llmkit import logging as llm_logging
from llmkit.testing import Reply, TransportRequest, install
from tests._support import OkSchema, make_record
from tests.logging._record_disk import (
    FEATURE,
    assert_delivery_available,
    call,
    check_contract,
    fake_answer,
    read_disk,
    settle,
    sink_installed,
)

_ERROR_ITEM_KEYS = ["loc", "msg", "type"]
_DISTINCTIVE = "ZEBRA-7731"


@pytest.fixture
def log_dir(tmp_path: Path) -> Iterator[Path]:
    assert_delivery_available()
    directory = tmp_path / "logs"
    with sink_installed(LocalYamlLogSink(directory)):
        yield directory


_VALIDATOR_RUNS: list[int] = []


class _Counted(BaseModel):
    """A schema whose validator counts its runs and rejects a negative ``n``."""

    n: int

    @field_validator("n")
    @classmethod
    def _non_negative(cls, value: int) -> int:
        _VALIDATOR_RUNS.append(value)
        if value < 0:
            raise ValueError("n must be non-negative")
        return value


def _outcomes(record: LLMCallRecord) -> list[RequestOutcome | None]:
    return [entry.get("outcome") for entry in record.requests]


def _rejected_types(outcome: RequestOutcome | None) -> list[str]:
    assert outcome is not None and outcome["status"] == "rejected", outcome
    errors = outcome["errors"]
    assert errors is not None
    for item in errors:
        assert list(item) == _ERROR_ITEM_KEYS, item
        assert isinstance(item["loc"], list)
    return [item["type"] for item in errors]


def _scripted(*answers: str | Reply) -> Callable[[TransportRequest], Reply]:
    """A fake answering each send with the next scripted answer."""
    replies = iter(answers)

    def fake(_request: TransportRequest) -> Reply:
        answer = next(replies)
        return answer if isinstance(answer, Reply) else Reply.text(answer)

    return fake


# --- the public type -------------------------------------------------------


def test_the_outcome_types_are_exported_beside_the_snapshot() -> None:
    assert llm_logging.RequestOutcome is RequestOutcome
    assert llm_logging.OutcomeErrorItem is OutcomeErrorItem
    assert "outcome" in RequestSnapshot.__optional_keys__
    assert RequestSnapshot.__required_keys__ == {"messages", "tools", "repair", "settings"}
    assert RequestOutcome.__required_keys__ == {"status", "errors"}
    assert OutcomeErrorItem.__required_keys__ == {"loc", "msg", "type"}
    # The original four keys still make a valid snapshot, for the type
    # checker and for runtime validation alike.
    four_keys: RequestSnapshot = {"messages": [], "tools": [], "repair": False, "settings": {}}
    assert TypeAdapter(RequestSnapshot).validate_python(four_keys) == four_keys


# --- a rejected round, then an accepted repair -------------------------------


@pytest.mark.parametrize(
    ("bad_answer", "expected_types", "expected_loc"),
    [
        ('{"ok": ', ["json_invalid"], []),
        ("{}", ["missing"], ["ok"]),
        ('{"ok": "maybe"}', ["bool_type"], ["ok"]),
    ],
    ids=["invalid-json", "missing-field", "wrong-type"],
)
async def test_a_rejected_round_then_an_accepted_repair(
    log_dir: Path, bad_answer: str, expected_types: list[str], expected_loc: list[object]
) -> None:
    with install(_scripted(bad_answer, '{"ok": true}')), capture_llm_records() as records:
        result = await llm_calls.structured_llm_call(
            "hi", OkSchema, feature=FEATURE, label="repaired", retry=NO_RETRY, schema_repairs=1
        )
    assert result == OkSchema(ok=True)
    (record,) = records
    rejected, accepted = _outcomes(record)
    assert _rejected_types(rejected) == expected_types
    assert rejected is not None and rejected["errors"] is not None
    assert rejected["errors"][0]["loc"] == expected_loc
    assert accepted == {"status": "accepted", "errors": None}
    # The repair entry is the one marked accepted, the first the one rejected.
    assert [entry["repair"] for entry in record.requests] == [False, True]

    _ = await settle()
    (disk,) = read_disk(log_dir)
    check_contract(disk)
    written = cast("list[dict[str, object]]", disk.body["requests"])
    assert [entry["outcome"] for entry in written] == [rejected, accepted]
    assert [list(entry)[-1] for entry in written] == ["outcome", "outcome"]


async def test_each_rejected_round_of_an_exhausted_repair_keeps_its_own_errors(
    log_dir: Path,
) -> None:
    with (
        install(_scripted('{"ok": ', "{}", '{"ok": "maybe"}')),
        capture_llm_records() as records,
        pytest.raises(StructuredOutputError) as raised,
    ):
        _ = await llm_calls.structured_llm_call(
            "hi", OkSchema, feature=FEATURE, label="exhausted", retry=NO_RETRY, schema_repairs=2
        )
    (record,) = records
    assert [_rejected_types(outcome) for outcome in _outcomes(record)] == [
        ["json_invalid"],
        ["missing"],
        ["bool_type"],
    ]
    # The last round's errors are also the exception's, as before.
    assert [error["type"] for error in raised.value.errors or []] == ["bool_type"]

    _ = await settle()
    (disk,) = read_disk(log_dir)
    check_contract(disk)
    assert disk.status == "ERROR"
    written = cast("list[dict[str, object]]", disk.body["requests"])
    assert [entry["outcome"] for entry in written] == _outcomes(record)


async def test_a_call_with_no_repair_allowance_records_its_one_rejection() -> None:
    with (
        install(_scripted("{}")),
        capture_llm_records() as records,
        pytest.raises(StructuredOutputError),
    ):
        _ = await llm_calls.structured_llm_call(
            "hi", OkSchema, feature=FEATURE, retry=NO_RETRY, schema_repairs=0
        )
    (record,) = records
    (outcome,) = _outcomes(record)
    assert _rejected_types(outcome) == ["missing"]


async def test_an_answer_accepted_first_time_is_marked_accepted(log_dir: Path) -> None:
    with install(fake_answer), capture_llm_records() as records:
        _ = await call("structured", label="clean")
    (record,) = records
    assert _outcomes(record) == [{"status": "accepted", "errors": None}]
    _ = await settle()
    (disk,) = read_disk(log_dir)
    check_contract(disk)


async def test_a_custom_validator_message_is_written_verbatim() -> None:
    with install(_scripted('{"n": -1}', '{"n": 2}')), capture_llm_records() as records:
        _ = await llm_calls.structured_llm_call(
            "hi", _Counted, feature=FEATURE, retry=NO_RETRY, schema_repairs=1
        )
    (record,) = records
    rejected, accepted = _outcomes(record)
    assert rejected == {
        "status": "rejected",
        "errors": [
            {"loc": ["n"], "msg": "Value error, n must be non-negative", "type": "value_error"}
        ],
    }
    assert accepted == {"status": "accepted", "errors": None}


# --- what an outcome never adds ------------------------------------------------


@pytest.mark.parametrize(
    ("answers", "repairs", "expected_count"),
    [
        # Measured at 8dcb5e0: the next entry's re-ask quotes the rejected
        # answer twice over (assistant turn and correction message), and an
        # exhausted repair keeps it once, in ``partial_text``.
        (['{"n": "' + _DISTINCTIVE + '"}', '{"n": 2}'], 1, 2),
        (['{"n": "' + _DISTINCTIVE + '"}'], 0, 1),
    ],
    ids=["repaired", "exhausted"],
)
async def test_no_outcome_copies_the_rejected_answer(
    log_dir: Path, answers: list[str], repairs: int, expected_count: int
) -> None:
    with install(_scripted(*answers)), capture_llm_records() as records:
        try:
            _ = await llm_calls.structured_llm_call(
                "hi", _Counted, feature=FEATURE, retry=NO_RETRY, schema_repairs=repairs
            )
        except StructuredOutputError:
            pass
    (record,) = records
    first = record.requests[0].get("outcome")
    assert _rejected_types(first) == ["int_type"]
    assert _DISTINCTIVE not in repr(first)
    _ = await settle()
    (disk,) = read_disk(log_dir)
    assert disk.path.read_text(encoding="utf-8").count(_DISTINCTIVE) == expected_count


class _TagA(BaseModel):
    kind: Literal["a"]


class _TagB(BaseModel):
    kind: Literal["b"]


class _Tagged(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    pet: _TagA | _TagB = Field(discriminator="kind")


@pytest.mark.parametrize(
    ("bad_answer", "error_type", "repairs", "count_at_8dcb5e0"),
    [
        ('{"pet": {"kind": "' + _DISTINCTIVE + '"}}', "union_tag_invalid", 1, 3),
        ('{"pet": {"kind": "' + _DISTINCTIVE + '"}}', "union_tag_invalid", 0, 2),
        ('{"pet": {"kind": "a"}, "' + _DISTINCTIVE + '": 1}', "extra_forbidden", 1, 2),
        ('{"pet": {"kind": "a"}, "' + _DISTINCTIVE + '": 1}', "extra_forbidden", 0, 2),
    ],
    ids=["tag-repaired", "tag-exhausted", "extra-key-repaired", "extra-key-exhausted"],
)
async def test_a_fragment_pydantic_names_is_kept_once_per_rejected_outcome(
    log_dir: Path, bad_answer: str, error_type: str, repairs: int, count_at_8dcb5e0: int
) -> None:
    """``msg`` and ``loc`` are kept as pydantic wrote them, so a value or key
    pydantic quotes from the answer gains exactly one copy per rejection."""
    answers = iter([bad_answer, '{"pet": {"kind": "a"}}'])
    with install(lambda _r: Reply.text(next(answers))), capture_llm_records() as records:
        try:
            _ = await llm_calls.structured_llm_call(
                "hi", _Tagged, feature=FEATURE, retry=NO_RETRY, schema_repairs=repairs
            )
        except StructuredOutputError:
            pass
    (record,) = records
    first = record.requests[0].get("outcome")
    assert _rejected_types(first) == [error_type]
    assert _DISTINCTIVE in repr(first)
    _ = await settle()
    (disk,) = read_disk(log_dir)
    assert disk.path.read_text(encoding="utf-8").count(_DISTINCTIVE) == count_at_8dcb5e0 + 1


@pytest.mark.parametrize(
    ("answers", "expected_runs"),
    [
        # Measured at 8dcb5e0: the rejected answer runs the validator once,
        # the accepted one twice (README: a second validation per paid answer).
        (['{"n": -1}', '{"n": 2}'], 3),
        (['{"n": 3}'], 2),
    ],
    ids=["repaired", "clean"],
)
async def test_recording_outcomes_runs_no_extra_validation(
    answers: list[str], expected_runs: int
) -> None:
    _VALIDATOR_RUNS.clear()
    with install(_scripted(*answers)):
        _ = await llm_calls.structured_llm_call(
            "hi", _Counted, feature=FEATURE, retry=NO_RETRY, schema_repairs=1
        )
    assert len(_VALIDATOR_RUNS) == expected_runs


# --- entries that keep no outcome ----------------------------------------------


async def test_a_response_with_no_choices_keeps_no_outcome(log_dir: Path) -> None:
    with (
        install(_scripted(Reply(no_choice=True))),
        capture_llm_records() as records,
        pytest.raises(StructuredOutputError, match="no choices"),
    ):
        _ = await llm_calls.structured_llm_call(
            "hi", OkSchema, feature=FEATURE, retry=NO_RETRY, schema_repairs=1
        )
    (record,) = records
    assert _outcomes(record) == [None]
    _ = await settle()
    (disk,) = read_disk(log_dir)
    check_contract(disk)
    written = cast("list[dict[str, object]]", disk.body["requests"])
    assert [entry["outcome"] for entry in written] == [None]


async def test_a_filtered_repair_round_keeps_no_outcome() -> None:
    with (
        install(_scripted("{}", Reply.text("nope", finish_reason="content_filter"))),
        capture_llm_records() as records,
        pytest.raises(ContentFilterError),
    ):
        _ = await llm_calls.structured_llm_call(
            "hi", OkSchema, feature=FEATURE, retry=NO_RETRY, schema_repairs=1
        )
    (record,) = records
    first, filtered = _outcomes(record)
    assert _rejected_types(first) == ["missing"]
    assert filtered is None


async def test_an_on_result_rejection_shows_in_error_not_in_the_outcome() -> None:
    def reject(_value: OkSchema) -> None:
        raise ResultValidationError("semantically wrong")

    with (
        install(fake_answer),
        capture_llm_records() as records,
        pytest.raises(ResultValidationError),
    ):
        _ = await llm_calls.structured_llm_call(
            "hi", OkSchema, feature=FEATURE, retry=NO_RETRY, on_result=reject
        )
    (record,) = records
    assert record.error is not None and record.error.startswith("ResultValidationError")
    assert _outcomes(record) == [{"status": "accepted", "errors": None}]


@pytest.mark.parametrize("family", ["text", "tool", "text_stream", "tool_stream"])
async def test_other_lanes_write_a_null_outcome(log_dir: Path, family: str) -> None:
    with install(fake_answer):
        _ = await call(family, label=family)  # pyright: ignore[reportArgumentType]  # test-data — parametrized family names
    _ = await settle()
    (disk,) = read_disk(log_dir)
    check_contract(disk)
    written = cast("list[dict[str, object]]", disk.body["requests"])
    assert written and all(entry["outcome"] is None for entry in written)


# --- a refused temperature inside a repair round --------------------------------


def _response(content: str) -> ModelResponse:
    response = ModelResponse(
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ]
    )
    response._hidden_params = {}  # mirror litellm's cost-lookup attribute
    return response


def _refusal() -> Exception:
    return litellm_errors.UnsupportedParamsError(
        message="gpt-5-mini doesn't support temperature=0.0. Only temperature=1 is supported.",
        llm_provider="openai",
        model="gpt-5-mini",
    )


def _provider() -> MagicMock:
    provider = MagicMock()
    provider.name = "OpenAI"
    provider.model = "gpt-5-mini"
    provider.completion_kwargs = MagicMock(return_value={"api_key": "k"})
    provider.native_kwargs = MagicMock(return_value={})
    provider.instructor_mode = instructor.Mode.JSON_SCHEMA
    provider.litellm_model = MagicMock(return_value="openai/gpt-5-mini")
    provider.reasoning_effort = None
    provider.strict_json_schema = False
    provider.single_tool_call_per_schema = False
    provider.supports_tool_choice = True
    provider.reasoning_kwargs = MagicMock(return_value={})
    return provider


@final
class _ScriptedLiteLLM:
    """Raise or answer each LiteLLM send in turn."""

    def __init__(self, *steps: Exception | str) -> None:
        self.steps: list[Exception | str] = list(steps)

    async def __call__(self, **_request: object) -> object:
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return _response(step)


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        # The first send is refused; its reissue is the answered dispatch.
        ([_refusal(), '{"ok": true}'], [None, "accepted"]),
        # A repair round's send is refused; its reissue carries the verdict.
        (['{"ok": "no"}', _refusal(), '{"ok": true}'], ["rejected", None, "accepted"]),
    ],
    ids=["first-round", "repair-round"],
)
async def test_a_refused_temperature_leaves_the_refused_entry_without_an_outcome(
    steps: list[Exception | str], expected: list[str | None]
) -> None:
    fake = _ScriptedLiteLLM(*steps)
    with (
        patch("llmkit._litellm.litellm.acompletion", side_effect=fake.__call__),
        capture_llm_records() as records,
    ):
        _ = await llm_calls.structured_llm_call(
            "hi",
            OkSchema,
            feature=FEATURE,
            provider=_provider(),
            temperature=0.0,
            retry=NO_RETRY,
            schema_repairs=1,
        )
    (record,) = records
    statuses = [None if outcome is None else outcome["status"] for outcome in _outcomes(record)]
    assert statuses == expected
    assert "additional_drop_params" in record.requests[expected.index("accepted")]["settings"]


# --- the sink -------------------------------------------------------------------


@pytest.mark.parametrize("limit", [None, 1], ids=["inline", "blob-limit"])
def test_the_sink_writes_a_null_outcome_last_on_a_four_key_snapshot(
    tmp_path: Path, limit: int | None
) -> None:
    four_keys: RequestSnapshot = {
        "messages": [{"role": "user", "content": "data:image/png;base64," + "A" * 64}],
        "tools": [],
        "repair": False,
        "settings": {"model": "openai/example"},
    }
    judged: RequestSnapshot = {
        "messages": [],
        "tools": [],
        "repair": True,
        "settings": {},
        "outcome": {"status": "accepted", "errors": None},
    }
    record = make_record(requests=[four_keys, judged])
    sink = LocalYamlLogSink(tmp_path, max_inline_blob_bytes=limit)
    assert sink.write_returning_path(record) is not None
    (disk,) = read_disk(tmp_path)
    written = cast("list[dict[str, object]]", disk.body["requests"])
    assert [list(entry) for entry in written] == [
        ["messages", "tools", "repair", "settings", "outcome"]
    ] * 2
    assert [entry["outcome"] for entry in written] == [None, judged["outcome"]]
    # The record's own entries are not changed by writing them.
    assert "outcome" not in record.requests[0]
