"""The YAML dumper that guarantees a ``safe_load``-able log file.

Registration order is load-bearing and therefore local to this module: the
``Enum`` representer must be added before the catch-all ``object`` one, since an
``Enum`` member is also an ``object`` and multi-representers match in
registration order. Both registrations are import-time side effects — anything
that dumps with this Dumper before they run would silently emit
``!!python/object`` tags.
"""

from __future__ import annotations

import enum

import yaml


class LogSafeDumper(yaml.SafeDumper):
    """:class:`yaml.SafeDumper` that degrades unknown objects to plain scalars.

    ``record.response`` is whatever the caller produced — typically a Pydantic
    ``model_dump()`` in python mode, which can carry Enum members, ``Decimal``,
    ``set``, datetime subclasses, and other arbitrary objects. The stock
    (unsafe) ``Dumper`` serializes those as ``!!python/object`` tags, which
    ``yaml.safe_load`` refuses to parse (breaking the documented
    safe-load-able analysis-tooling contract) and which are an
    arbitrary-code-execution hazard for anyone using full ``yaml.load``.

    This dumper keeps the standard types (str/int/float/bool/None/dict/list,
    dates, sets, …) exactly as ``SafeDumper`` renders them, and registers two
    fallbacks for everything else: an :class:`enum.Enum` member is rendered as
    its ``.value`` (the payload, not the Python identity), and any other
    unrepresentable object is rendered as ``str(obj)``. The log therefore
    always contains plain, safe-load-able YAML regardless of what the sink is
    fed.

    A multi-line string is written as a literal block (``|``), so a prompt,
    an answer or a traceback reads in the file as it was sent, line for line,
    instead of as one escaped double-quoted line. PyYAML's emitter still falls
    back to a quoted scalar when a literal block cannot represent the string
    exactly (trailing spaces on a line, control characters), so the value
    ``safe_load`` returns is always the original string.
    """


def _represent_enum(dumper: yaml.SafeDumper, data: enum.Enum) -> yaml.Node:
    """Render an Enum member as its underlying ``.value``."""
    return dumper.represent_data(data.value)  # pyright: ignore[reportAny, reportUnknownMemberType]  # raw-llm — Enum payload is arbitrary; yaml stubs leave represent_data untyped


def _represent_fallback(dumper: yaml.SafeDumper, data: object) -> yaml.Node:
    """Render any otherwise-unrepresentable object as a plain string scalar."""
    try:
        text = str(data)
    except Exception:
        # A hostile/broken __str__ must not break logging; object.__repr__
        # never raises.
        text = object.__repr__(data)
    return dumper.represent_str(text)


# Characters YAML also reads as line breaks. Inside a literal block they would
# come back as breaks, with the block's indent added, so a string holding one
# keeps SafeDumper's quoted form.
_OTHER_BREAKS = frozenset("\x85\u2028\u2029\r")


def _represent_str(dumper: yaml.SafeDumper, data: str) -> yaml.Node:
    """A multi-line string as a literal block; anything else as SafeDumper does."""
    if "\n" in data and not _OTHER_BREAKS.intersection(data):
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")  # pyright: ignore[reportUnknownMemberType]  # yaml stubs leave represent_scalar's value untyped
    return dumper.represent_str(data)


LogSafeDumper.add_representer(str, _represent_str)
# Enum first: multi-representers match in registration order, and an Enum
# member is also an ``object``, so the generic fallback would shadow it.
LogSafeDumper.add_multi_representer(enum.Enum, _represent_enum)
LogSafeDumper.add_multi_representer(object, _represent_fallback)
