# Agent guide

Guidance for AI coding agents working in this repository. Everything here is
harness-agnostic; the human-facing context lives in [README.md](README.md) and
[CONTRIBUTING.md](CONTRIBUTING.md), which this file points into rather than
repeats. Claude Code loads this nested guide on Read only, not on Write or Edit;
read it before changing library files.

## What this is

`llmkit` — a thin, opinionated, local-first structured-output and logging
layer over LiteLLM, with one call that is not a chat completion: a decision
call that asks closed questions and returns each answer's probabilities.
Published to PyPI as **`omg-llmkit`**; the import name is `llmkit`. The
library owns call ergonomics, structured-output mode pinning, rate limiting,
and logging; it is deliberately **not** a gateway and does not reimplement
transport. Design promises: [PRINCIPLES.md](PRINCIPLES.md).

Layout: `src/llmkit/` is the package; `tests/` is the offline suite;
`tests/integration/` is the live half (see below before touching it).

Inside the package, the six subpackages are where the substance lives and each
one's `__init__.py` docstring names its own modules: `calls/` (the public call
surface, one module per family: five chat families and `decision`, whose
transport is `litellm.adecisions` rather than a chat completion),
`providers/` (one per vendor behind a single dispatch), `rate_limiting/`,
`logging/`, `cache/` (the response-cache seam) and `json_schema/`. The rest
are single modules: `retry`, `exceptions`, `options`, `decisions` (the
decision call's question, answer and result types and
`DecisionRefusedError`), `capture`, `run_scope`, `sync`, `tools`, `testing`
(the public fake transport downstream projects test with), `_types`, `_latch`
(the warn-once latch the log sinks and the cache share), `_messages` (the
litellm-free request pieces the transport and the cache key both use),
`_transport` (llmkit's own request, response and stream-chunk types, and the
slot `testing` installs a fake in), and `_litellm` (the only place that
*calls* LiteLLM — two other modules touch it narrowly: `exceptions` resolves
litellm's 503 class lazily, and the Anthropic provider reads one capability
helper). Start from the subpackage `__init__` when you need the design
rationale — that is where it is kept.

Provider-error normalization belongs at `_litellm`'s buffered and streaming
boundaries. The public owned errors and custom-policy compatibility contract
are documented under [Retries](README.md#retries); `with_retries` itself only
classifies errors and does not normalize independent raw provider calls.

## Setup

```bash
uv sync            # installs the dev group; the [bedrock]/[vertex] extras come with it
```

## Checks before a PR

[docs/work/definition-of-done.md](docs/work/definition-of-done.md) is the single
list of required checks — what each applies to, the CI status that reports it,
and the docs-only lane. The four every code change needs:

```bash
uv run ruff check .
uv run ruff format --check .
uv run python scripts/typecheck.py
uv run pytest
```

Notes that bite agents:

- `basedpyright` runs in its `recommended` tier with **no baseline** — any
  new finding fails CI. Prefer precise types; when a suppression is forced,
  it must name the rule and say why (the `raw-*` tag convention is in
  CONTRIBUTING).
- Plain `uv run pytest` runs only the offline half of the suite: green with
  no network and no credentials, everywhere.
- New behavior needs a test.

## Live tests — read before touching `tests/integration/`

The live tests make real provider calls and run **only** under
`pytest --run-live`, which needs provider credentials you almost certainly
don't have. Two rules protect the suite's design, and the definition of done
states both — do not "fix" either as if it were a bug: live tests are selected
by the flag alone, never by a key being present, and under the flag a missing
key is a hard failure, not a skip.

Provider behavior (mode pins, default model ids) is measured against live
APIs, not assumed — a change to a pin needs a live measurement behind it,
which in practice means a maintainer runs the live suite against your PR.

## Conventions

- `main` is linear: pull requests are **squash-merged**, one commit per
  change. Force pushes to `main` are blocked.
- Keep the public surface small — `llmkit` owns call ergonomics, not
  transport.
- No `dict[str, Any]` / bare `Any`; use precise types.
- Hard cuts over deprecation shims for internal changes.
