"""The reader's guide the default sink writes into every folder it writes to.

``README.md`` tells an agent opening the folder cold what the records cannot
say about themselves. Pinned here:

* **Where** — every folder the sink writes a record to: an explicit
  ``log_dir``, one chosen by ``LLMKIT_LOG_DIR``, the project-root default and
  the per-user fallback; after a successful write only.
* **When it is rewritten** — only when its first line is llmkit's marker
  naming a lower ``format_version``. An equal or newer guide, and any
  ``README.md`` without the marker, are left exactly as they are.
* **How** — created owner-only like the records (POSIX), replaced through a
  private temporary file so a rewrite is owner-only too, checked once per
  folder per sink and again when the sink recreates the folder.
* **Best-effort** — a guide that cannot be written is logged at DEBUG and
  never fails the write or shows in :func:`~llmkit.get_logging_health`.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path

import pytest

from llmkit import LocalYamlLogSink, configure_llm_logging, get_logging_health
from llmkit.logging import RECORD_FORMAT_VERSION, write_llm_log
from llmkit.logging._paths import LOG_DIR_ENV_VAR, per_user_log_dir
from llmkit.logging.local_yaml import GUIDE_FILENAME
from tests._support import make_record

_POSIX_ONLY = pytest.mark.skipif(os.name != "posix", reason="permission bits are POSIX-only")
_MARKER = f"<!-- llmkit log guide; format_version: {RECORD_FORMAT_VERSION} -->"


def _guide(log_dir: Path) -> str:
    return (log_dir / GUIDE_FILENAME).read_text(encoding="utf-8")


def _write(sink: LocalYamlLogSink, label: str = "call") -> Path:
    path = sink.write_returning_path(make_record(label=label))
    assert path is not None
    return path


# 1. Where.


def test_an_explicit_folder_gets_the_guide(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    _ = _write(LocalYamlLogSink(log_dir))
    text = _guide(log_dir)
    assert text.splitlines()[0] == _MARKER
    assert f"record format version {RECORD_FORMAT_VERSION};" in " ".join(text.split())


def test_an_environment_selected_folder_gets_the_guide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(LOG_DIR_ENV_VAR, str(tmp_path / "envlogs"))
    path = _write(LocalYamlLogSink())
    assert path.parent == tmp_path / "envlogs"
    assert _guide(path.parent).startswith(_MARKER)


def test_the_project_root_default_gets_the_guide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(LOG_DIR_ENV_VAR, raising=False)
    project = tmp_path / "proj"
    project.mkdir()
    _ = (project / "pyproject.toml").write_text("[project]\n")
    monkeypatch.chdir(project)
    path = _write(LocalYamlLogSink())
    assert path.parent == project / "data" / "llm-logs"
    assert _guide(path.parent).startswith(_MARKER)


def test_the_per_user_fallback_folder_gets_the_guide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One sink, two folders over its life: the fallback is guided too."""
    monkeypatch.delenv(LOG_DIR_ENV_VAR, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    project = tmp_path / "proj"
    project.mkdir()
    _ = (project / "pyproject.toml").write_text("[project]\n")
    _ = (project / "data").write_text("occupied")  # the project folder cannot be made
    monkeypatch.chdir(project)
    path = _write(LocalYamlLogSink())
    assert path.parent == per_user_log_dir()
    assert _guide(path.parent).startswith(_MARKER)


def test_a_failed_write_leaves_no_guide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Seeded after a successful write, never before it."""

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("dump failed")

    monkeypatch.setattr("llmkit.logging.local_yaml.yaml.dump", _boom)
    log_dir = tmp_path / "logs"
    assert LocalYamlLogSink(log_dir).write_returning_path(make_record()) is None
    assert not (log_dir / GUIDE_FILENAME).exists()


def test_the_guide_is_short() -> None:
    from llmkit.logging import local_yaml

    text = local_yaml._GUIDE_TEXT.format(format_version=RECORD_FORMAT_VERSION)
    assert len(text.splitlines()) <= 30
    # A wrapped line that began with a number and a dot would render as a list.
    assert not [line for line in text.splitlines() if re.match(r"\d+\. ", line)]


def test_the_guide_names_the_questions_key_last_in_the_body() -> None:
    """A decision record's probabilities are unreadable without its questions.

    The guide's body order ends with ``questions``, as the YAML writer does.
    """
    from llmkit.logging import local_yaml

    text = " ".join(local_yaml._GUIDE_TEXT.format(format_version=RECORD_FORMAT_VERSION).split())
    order = re.search(r"`prompt`, `requests` and `questions`[^.]* in order\.", text)
    assert order is not None, "the guide's body order does not end with `questions`"


# 2. When it is rewritten.


@pytest.mark.parametrize("older", [0, RECORD_FORMAT_VERSION - 1])
def test_an_older_guide_is_rewritten(tmp_path: Path, older: int) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    _ = (log_dir / GUIDE_FILENAME).write_text(
        f"<!-- llmkit log guide; format_version: {older} -->\nold text\n"
    )
    _ = _write(LocalYamlLogSink(log_dir))
    assert _guide(log_dir).startswith(_MARKER)
    assert "old text" not in _guide(log_dir)


@pytest.mark.parametrize(
    "existing",
    [
        f"{_MARKER}\nan edited guide of the same format\n",
        "<!-- llmkit log guide; format_version: 99 -->\na newer llmkit's guide\n",
        "# My project's notes\n\nThis folder is ours.\n",
        f"Notes first.\n{_MARKER}\n",
        "",
    ],
    ids=["equal", "newer", "foreign", "marker-not-first", "empty"],
)
def test_an_equal_newer_or_foreign_readme_is_left_alone(
    tmp_path: Path, existing: str, caplog: pytest.LogCaptureFixture
) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    _ = (log_dir / GUIDE_FILENAME).write_text(existing)
    with caplog.at_level(logging.DEBUG, logger="llmkit.logging"):
        _ = _write(LocalYamlLogSink(log_dir))
    assert _guide(log_dir) == existing
    assert not [r for r in caplog.records if "log guide" in r.getMessage()]
    assert [p.name for p in log_dir.iterdir() if p.name.endswith(".part")] == []


# 3. How.


@_POSIX_ONLY
def test_a_created_guide_is_owner_only(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    _ = _write(LocalYamlLogSink(log_dir))
    assert (log_dir / GUIDE_FILENAME).stat().st_mode & 0o777 == 0o600


@_POSIX_ONLY
def test_a_rewritten_guide_is_owner_only_even_if_the_old_one_was_not(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    old = log_dir / GUIDE_FILENAME
    _ = old.write_text("<!-- llmkit log guide; format_version: 0 -->\n")
    os.chmod(old, 0o644)
    _ = _write(LocalYamlLogSink(log_dir))
    assert (log_dir / GUIDE_FILENAME).stat().st_mode & 0o777 == 0o600


def test_the_guide_is_checked_once_per_folder_per_sink(tmp_path: Path) -> None:
    """A guide the user deleted is not recreated by every later write."""
    log_dir = tmp_path / "logs"
    sink = LocalYamlLogSink(log_dir)
    _ = _write(sink, "one")
    (log_dir / GUIDE_FILENAME).unlink()
    _ = _write(sink, "two")
    assert not (log_dir / GUIDE_FILENAME).exists()
    # A new sink (a new process, typically) checks again.
    _ = _write(LocalYamlLogSink(log_dir), "three")
    assert (log_dir / GUIDE_FILENAME).exists()


def test_a_folder_the_sink_recreates_gets_the_guide_again(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    sink = LocalYamlLogSink(log_dir)
    _ = _write(sink, "one")
    shutil.rmtree(log_dir)
    _ = _write(sink, "two")
    assert _guide(log_dir).startswith(_MARKER)


def test_the_guide_is_written_without_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_links(*_args: object, **_kwargs: object) -> None:
        raise PermissionError(1, "hard links unsupported")

    monkeypatch.setattr("llmkit.logging.local_yaml.os.link", _no_links)
    log_dir = tmp_path / "logs"
    _ = _write(LocalYamlLogSink(log_dir))
    assert _guide(log_dir).startswith(_MARKER)
    assert [p.name for p in log_dir.iterdir() if p.name.endswith(".part")] == []


# 4. Best-effort.


def test_an_unwritable_guide_is_logged_at_debug_and_not_counted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log_dir = tmp_path / "logs"
    (log_dir / GUIDE_FILENAME).mkdir(parents=True)  # a directory where the file goes
    configure_llm_logging(LocalYamlLogSink(log_dir))
    try:
        with caplog.at_level(logging.DEBUG, logger="llmkit.logging"):
            assert write_llm_log(make_record()) is not None
        health = get_logging_health()
    finally:
        configure_llm_logging(None)
    assert (health.written, health.failed, health.degraded) == (1, 0, 0)
    messages = [r for r in caplog.records if "log guide" in r.getMessage()]
    assert [r.levelno for r in messages] == [logging.DEBUG]


def test_a_foreign_readme_that_is_not_utf8_is_left_alone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    existing = "Notes de l'équipe\n".encode("latin-1")
    _ = (log_dir / GUIDE_FILENAME).write_bytes(existing)
    with caplog.at_level(logging.DEBUG, logger="llmkit.logging"):
        _ = _write(LocalYamlLogSink(log_dir))
    assert (log_dir / GUIDE_FILENAME).read_bytes() == existing
    assert not [r for r in caplog.records if "log guide" in r.getMessage()]
