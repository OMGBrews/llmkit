# Contributing

Thanks for your interest. This is a small, opinionated, best-effort project — see
the scope notes in the [README](README.md). Bug reports and focused pull requests
are welcome; large feature proposals may not be a fit for the library's
deliberately-thin design, so please open an issue to discuss before investing in
a big change.

## Development setup

```bash
uv sync
```

## Checks must pass

Before opening a PR, run the four checks every code change needs:

```bash
uv run ruff check .
uv run ruff format --check .
uv run python scripts/typecheck.py          # recommended tier, clean with no baseline
uv run pytest
```

The type-check launcher selects the running Python explicitly, including when
`UV_PROJECT_ENVIRONMENT` names a non-default environment. Keep type checks
routed through it; plain basedpyright can discover a different `.venv`.

The complete list — the dependency-floors and wheel smoke-test jobs CI adds, the
documentation link check, the docs-only lane, and when a change also needs the
live provider suite — is in
[`docs/work/definition-of-done.md`](docs/work/definition-of-done.md).

basedpyright runs in its `recommended` tier (stricter than the `standard`
default, and at least as strict as the editor extension's defaults) and is clean
at **0 errors, 0 warnings with no baseline** — there is no `.basedpyright/baseline.json`,
so **any new finding fails CI**. The untyped LiteLLM/instructor surface is given
precise types at the boundary; every suppression that remains is an inline
`# pyright: ignore[<rule>]` comment naming the specific rule it silences —
there are no file-level rule disables anywhere in the package. Two conventions
govern them: a suppression forced by an untyped or loosely-typed **third-party
surface** carries a `raw-*` tag naming the culprit (`raw-llm` for
LiteLLM/instructor/yaml, `raw-pydantic` for pydantic's `Any`-typed seams) —
these cluster in `_litellm.py`, `json_schema/emitted.py`, and `logging/`; the
rest (pytest fixtures invoked by name, test helpers, runtime guards at a public
boundary) carry a short trailing reason comment instead. Prefer real types; when
you must suppress, name the rule and say why (with a `raw-*` tag when a
third-party type forces it), and never suppress to quiet a finding in new code
that could be typed precisely.

One structural rule falls out of `reportPrivateUsage` being an **error** in
`src`: it fires on a leading-underscore symbol used outside its declaring
module, for an import *and* for attribute access. So a symbol that crosses a
module boundary carries a public name even when it is package-internal, and
privacy is expressed by the *module* name instead — `llmkit/_types.py`,
`llmkit/rate_limiting/_tuning.py` and friends hold public-named symbols. What
is public is what `llmkit.__all__` and each subpackage's `__all__` list, not
whatever happens to lack an underscore.

Please run them locally before opening a PR. New behavior needs a test.

### Live provider tests

The suite is split into two explicit, non-overlapping halves, and which half a
test belongs to never changes with your environment:

- **Offline tests** (the default) never touch the network or read a credential.
  Plain `uv run pytest` runs *only* these, so it's green everywhere with no keys
  — on your laptop and in CI alike.
- **Live tests** (`tests/integration/`, marked `@pytest.mark.live`) make a real
  structured call against each provider to prove the model strings,
  `instructor.Mode` pinning, and credential kwargs are accepted by the live
  APIs. They run **only** when you pass `--run-live` — never merely because a key
  happens to be in your environment. Under `--run-live` every one **must pass**:
  a missing key or unreachable server is a hard failure, not a skip.

Run the full live suite (export every key first):

```bash
export OPENROUTER_API_KEY=sk-or-...   # https://openrouter.ai/keys
export GEMINI_API_KEY=...             # https://aistudio.google.com/apikey
export ANTHROPIC_API_KEY=sk-ant-...   # https://console.anthropic.com/settings/keys
export OPENAI_API_KEY=sk-...          # https://platform.openai.com/api-keys
export DEEPSEEK_API_KEY=...           # https://platform.deepseek.com/api_keys
export CEREBRAS_API_KEY=...           # https://cloud.cerebras.ai
export MOONSHOT_API_KEY=...           # https://platform.kimi.ai
export QWENCLOUD_API_KEY=...          # https://www.qwencloud.com (a Singapore-region key, or set QWENCLOUD_API_BASE)
uv run pytest tests/integration --run-live -v
```

If the keys are in a `.env` file, export them all with `set -a; . ./.env; set +a`
before running pytest.

To exercise just one provider you hold a key for, select it explicitly instead
of relying on which keys are set: `uv run pytest tests/integration --run-live -k openai`.

Ollama needs no key — just a reachable server. Run `ollama serve` and pull the
smoke model (`ollama pull llama3.2`). By default the test talks to
`http://localhost:11434`; set `OLLAMA_HOST` to point at your server if it runs
elsewhere (for example, when Ollama runs on the Docker host, point it at
`http://host.docker.internal:11434`).

AWS Bedrock is the one deliberate exception to "every live test must pass under
`--run-live`" — and the exception is narrow. Unlike the others it has no API
key: it authenticates through the ambient **AWS credential chain** and needs the
`boto3`-bearing extra. The *only* allowed skip is structural —
`pytest.importorskip("boto3")` when the extra isn't installed. Once `boto3` is
present, the usual hard-fail rule applies: a missing region
(`AWS_REGION_NAME`/`AWS_REGION`) or an unresolvable credential chain **fails**
the test under `--run-live`, exactly like a missing key for any other provider.
To run it, provide AWS credentials plus a region (`uv sync` already installs the
`[bedrock]` extra via the `dev` dependency group):

```bash
uv sync
export AWS_REGION_NAME=us-east-1   # plus credentials via the standard AWS chain
uv run pytest tests/integration --run-live -k bedrock
```

**Gemini Enterprise Agent Platform (formerly Vertex AI)** is the same kind of structural exception. Like Bedrock it
has no API key — it authenticates through Google **Application Default
Credentials** and needs the `google-auth`-bearing `[vertex]` extra — so its only
allowed skip is `pytest.importorskip("google.auth")` when the extra isn't
installed. Once present, a missing project (`VERTEXAI_PROJECT`, else `GOOGLE_CLOUD_PROJECT`),
a missing `VERTEXAI_LOCATION`, or an unresolvable ADC chain **fails** the test under
`--run-live`. `vertex_location` selects the data-residency region. The suite's
default model needs the `global`, `us`, or `eu` multi-region endpoint, so the
example uses `us`; a regional value such as `europe-west4` pins in-region
processing but may not serve that model. This test is where Google's Agent
Platform `Mode.JSON_SCHEMA` pin is *measured*:

```bash
uv sync                      # the dev group already pulls [vertex]
gcloud auth application-default login          # resolvable ADC
export VERTEXAI_PROJECT=my-gcp-project VERTEXAI_LOCATION=us
uv run pytest tests/integration --run-live -k vertex
```

## Adding an error to the log-folder fallback

The default `LocalYamlLogSink` moves from an unusable project folder to the
per-user state directory only on the `errno` values in `FALLBACK_ERRNOS`
(`src/llmkit/logging/_paths.py`). An error belongs there only when it means
the location can never hold this process's files; a transient or
record-specific error (a full disk, a quota, too many open files, an
over-long name) must keep failing visibly, because moving the logs would hide
a problem the user has to fix. To add one:

1. Reproduce the failure and note the `errno` it raises and where: creating
   the folder, or opening the first record's file. Errors from any later step
   never trigger the move.
2. Add the `errno` constant to `FALLBACK_ERRNOS`.
3. Add it to `_DECIDED_ERRNOS` in `tests/logging/test_default_dir_fallback.py`,
   which runs every listed error through the fallback, and, where the error
   can be produced on a real filesystem, add a case that produces it (as the
   symlink cases do) and fails without the addition. Mention the error in the
   README's [Where the logs go](README.md#where-the-logs-go).

## Conventions

- Keep the public surface small — `llmkit` owns the call ergonomics, not transport.
- No `dict[str, Any]` / bare `Any`; use precise types (basedpyright enforces this).
- Hard cuts over deprecation shims for internal changes.

## See also

- [`README.md`](README.md) — what `llmkit` is, how to use it, and its scope.
- [`PRINCIPLES.md`](PRINCIPLES.md) — the design principles behind the library.
- [`docs/work/definition-of-done.md`](docs/work/definition-of-done.md) — every required check and when it applies.
- [`SECURITY.md`](SECURITY.md) — how to report a vulnerability.
- [`CHANGELOG.md`](CHANGELOG.md) — release history.
