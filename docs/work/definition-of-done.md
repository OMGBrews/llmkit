# Definition of done

The evidence a change to `llmkit` needs before it counts as done, for contributors and
maintainers alike. The shape follows the shared
[definition-of-done schema](https://github.com/OMGBrewmaster/workshop/blob/main/docs/definition-of-done-schema.md)
in the public OMG Brews Workshop repository, which also holds the
[standing rule](https://github.com/OMGBrewmaster/workshop/blob/main/docs/definition-of-done.md)
it serves.

## Repository profile

- Declared unit: `OMGBrews/llmkit`, published to PyPI as `omg-llmkit` (import name
  `llmkit`). This contract applies to a standalone clone; no maintainer workspace
  is needed to contribute or run the public checks.
- Profile: [shared or released software](https://github.com/OMGBrewmaster/workshop/blob/main/docs/verification-profiles.md#profiles).
- Production evidence: Not applicable — shared or released software.
- Default landing route: pull request, squash-merged.
- Landing enforcement: procedural.
- Enforcement evidence: observed 2026-10-08 with
  `gh api repos/OMGBrews/llmkit/rules/branches/main` — the active `protect-main` ruleset
  carries only `deletion` and `non_fast_forward`, and classic branch protection is not
  configured (`branches/main/protection` returns 404). Nothing requires a pull request or a
  green status; the requirements below hold because maintainers follow this page.
- Strengthened for: immutable PyPI releases — a published version can never be replaced,
  so a release re-runs CI at the exact tag and needs the live provider suite (see
  [Release requirements](#release-requirements)).

## Pre-commit feedback

None — no hooks are configured; the landing commands below are fast enough to run before
each commit.

## Landing requirements

Run `uv sync` once first; it installs the `dev` group that provides `ruff`, `basedpyright`
and `pytest`. Every command runs from the repository root. In CI the `check` job runs the
first four requirements in five matrix cells (`check (ubuntu-latest, 3.12)` and its
siblings), and `ci-ok` succeeds only when every CI job does.

- **Lint**
  - Command: `uv run ruff check .`
  - Pass condition: exit 0.
  - Applies to: every change outside the docs-only surface.
  - Evidence type: automated
  - Enforcement: procedural
  - Evidence state: available
  - CI status: `check (…)` matrix cells, `ci-ok`
- **Format**
  - Command: `uv run ruff format --check .`
  - Pass condition: exit 0, using the exactly pinned `ruff` from `uv sync` — format output
    is version-sensitive, so a system `ruff` is not this evidence.
  - Applies to: every change outside the docs-only surface.
  - Evidence type: automated
  - Enforcement: procedural
  - Evidence state: available
  - CI status: `check (…)` matrix cells, `ci-ok`
- **Types**
  - Command: `uv run python scripts/typecheck.py`
  - Pass condition: 0 errors, 0 warnings. The `recommended` tier runs with no baseline, so
    any new finding fails.
  - Applies to: every change outside the docs-only surface.
  - Evidence type: automated
  - Enforcement: procedural
  - Evidence state: available
  - CI status: `check (…)` matrix cells, `ci-ok`
- **Offline tests**
  - Command: `uv run pytest`
  - Pass condition: exit 0 with no network and no credentials. New behavior needs a test.
  - Applies to: every change outside the docs-only surface.
  - Evidence type: automated
  - Enforcement: procedural
  - Evidence state: available
  - CI status: `check (…)` matrix cells, `ci-ok`
- **Dependency floors**
  - Command: `uv run --no-sync pytest`
  - Pass condition: exit 0 in an environment installed immediately beforehand with
    `uv sync --resolution lowest-direct`, so the tests run against the lowest declared
    versions of the direct dependencies. Keep `--no-sync`: without it `uv run` re-resolves
    at the highest versions and reinstalls them before the tests run.
  - Applies to: any change to `pyproject.toml` or to code that may rely on a newer
    `litellm`, `instructor`, `pydantic`, `jsonschema` or `referencing` API than the declared floor.
  - Evidence type: automated
  - Enforcement: procedural
  - Evidence state: available
  - CI status: `floors`, `ci-ok`
  - Run `uv sync` afterwards to restore the normal environment.
- **Wheel smoke test**
  - Command: `uv build`
  - Pass condition: the build succeeds and the built wheel, installed into a clean
    environment, imports with its `py.typed` marker, a version matching the wheel, and the
    `omg_llmkit` redirect shim. CI performs the install-and-import half.
  - Applies to: every change outside the docs-only surface.
  - Evidence type: automated
  - Enforcement: procedural
  - Evidence state: available
  - CI status: `package`, `ci-ok`
- **Documentation links**
  - Command: `python3 scripts/check_doc_links.py`
  - Pass condition: exit 0; the final line reports that all relative links resolve.
  - Applies to: every change, including docs-only changes.
  - Evidence type: automated
  - Enforcement: procedural
  - Evidence state: available
  - CI status: `docs-links`, `ci-ok`
- **Live provider suite**
  - Command: `uv run pytest tests/integration --run-live`
  - Pass condition: every live test passes with every provider's credentials loaded. A
    missing credential is a failure, not a skip; the only allowed skips are the structural
    `importorskip`s for the optional Bedrock and Gemini Enterprise Agent Platform (formerly Vertex AI) extras.
  - Applies to: a change to a structured-output mode pin, a default model id, or a
    provider adapter.
  - Evidence type: automated
  - Enforcement: procedural
  - Evidence state: available
  - CI status: none
  - The evidence needs every provider's credentials. A contributor without them cannot
    produce it and asks a maintainer to run the suite against the pull request.

### Docs-only surface

The paths below are read by no landing check except **Documentation links**:
`ruff` and `basedpyright` read Python only (`pyrightconfig.json` includes `src`, `tests`
and `scripts`), `pytest` collects only `tests/` with no doctest globs, and the package
build reads only `README.md`, which `pyproject.toml` names as the long description — so
`README.md`, `LICENSE`, and everything under `src/`, `tests/`, `scripts/` and `.github/`
are deliberately absent. A diff confined to these paths takes the docs-only lane: run the
link check and nothing else.

<!-- DOCS-ONLY:BEGIN — paths no check in this repo reads except the docs-links check; read by Workshop's Tools/docs-only-diff.sh. DO NOT REMOVE. -->
docs/
CHANGELOG.md
CONTRIBUTING.md
PRINCIPLES.md
SECURITY.md
AGENTS.md
<!-- DOCS-ONLY:END -->

Classify a diff with the predicate rather than by eye, from a checkout of the public
[Workshop](https://github.com/OMGBrewmaster/workshop) repository:

```bash
bash <workshop>/Tools/docs-only-diff.sh <base-sha>   # 0 = docs-only; 1 = full requirements; 2 = cannot decide
```

Exit 2 means "cannot decide" and selects the full requirements, never a pass. The
predicate exits 2 when this block is missing or malformed.

## Release requirements

Maintainers cut releases; authorization and the release runbook live in the maintainers'
work environment, not in this repository.

- **Live provider suite at the release candidate**
  - Command: `uv run pytest tests/integration --run-live`
  - Pass condition: exit 0 at the commit to be tagged, with every provider's credentials
    loaded and **no live test skipped** — the summary line shows passes only. A skip means
    an optional extra was not installed, which leaves that provider unverified.
  - Applies to: every release. There is no partial-coverage exception: a provider that
    cannot be run blocks the release until it can.
  - Evidence type: automated
  - Enforcement: procedural
  - Evidence state: available
  - Strengthened for immutable PyPI releases: landing asks for this suite only when a
    provider-facing surface changes; a release asks for it every time.
  - The evidence needs every provider's credentials, which only maintainers hold.
- **CI at the exact released ref**
  - Command: `.github/workflows/publish.yml`
  - Pass condition: the workflow's `ci` job, which calls `.github/workflows/ci.yml` on the
    release ref, passes every CI job at the tagged ref before anything is built for
    upload; the `build` job needs it.
  - Applies to: every release.
  - Evidence type: automated
  - Enforcement: procedural
  - Evidence state: available
  - Strengthened for immutable PyPI releases: CI already ran when the commit landed, and
    runs again at the exact tag because a published version cannot be replaced.
  - Nobody runs this by hand: publishing a GitHub Release, or a manual dispatch, starts
    the workflow.
- **Immutable version identity**
  - Command: `.github/workflows/publish.yml`
  - Pass condition: the version the workflow builds from git tags equals the `vX.Y.Z`
    release tag (or the `confirm_version` input of a manual dispatch), and the wheel is
    published to PyPI as `omg-llmkit` through Trusted Publishing.
  - Applies to: every release.
  - Evidence type: automated
  - Enforcement: procedural
  - Evidence state: available
  - Nobody runs this by hand: the same workflow run performs it.

## Deployment requirements

Not applicable — `llmkit` is a library; the applications that install it own their
deployments.

## Known gaps

- No landing requirement is platform-enforced: as of 2026-10-08 no rule requires a pull
  request or any status, including `ci-ok` (see the enforcement evidence above).
- `scripts/check_doc_links.py` checks relative file targets only: `#heading` anchors and
  external URLs are not validated.
- The live provider suite does not run in this repository's CI, because it needs provider
  credentials; its evidence comes from a maintainer's run.
- Whether a PyPI upload route exists outside `publish.yml` is unconfirmed, so the release
  requirements are recorded as procedural.
- The weekly scheduled CI run has no skip-count ceiling and prints no skip reasons, and
  its failures and missed or late runs are reported only in the Actions history. The
  maintainers' work environment tracks both.

## Scheduled verification

- **Weekly dependency resolution**
  - Command: `.github/workflows/ci.yml`
  - Pass condition: All five operating system and Python cells, floor tests, installed wheel smoke test and links succeed. Require `ci-ok` to confirm four successful upstream jobs.
  - Schedule: Mondays at 06:00 UTC.
  - Runs in: GitHub Actions on hosted Linux, macOS and Windows runners.
  - Conditional on: unconditional
  - Skip report: No change filter, and a skipped or cancelled upstream job fails the summary. Pytest prints skip counts but not reasons. Expected skips, by reason: the 110 live tests without `--run-live`; a few route and environment tests that do not apply to a provider, such as Google AI Studio having no default endpoint; and tests bound to another operating system. Windows skips about 40 more, because fork, permission bits and other POSIX filesystem tests do not run there. macOS skips three more whose reasons the hosted log does not show. Other systems skip the Windows creation-mode measurement. No skip-count ceiling exists, so a run whose suite mostly skipped would still pass; see Known gaps.
  - Failure report: Check the CI run and individual job logs in Actions. No issue is filed by this workflow.
  - Evidence type: automated
  - Evidence state: available

This rechecks changing dependencies even on an unchanged branch. The maintainer
wrapper separately tests live providers on Mondays at 04:17 UTC. Public CI
requires no live provider credentials.

## Wrinkles

- **Plain `uv run pytest` is only half the suite.** Live tests are selected by `--run-live`
  and by nothing else — never by whether a key happens to be in the environment — so the
  same command behaves identically on every machine. Both that rule and the
  missing-key-fails rule are deliberate design, not bugs to fix.
- **`uv.lock` is gitignored**, so every CI run re-resolves from `pyproject.toml`; the weekly
  scheduled CI run re-tests the newest resolution even when nobody pushes.

## See also

- [`docs/README.md`](../README.md) — what each document under `docs/` is for
- [`CONTRIBUTING.md`](../../CONTRIBUTING.md) — setup and the contribution workflow
- [`AGENTS.md`](../../AGENTS.md) — guidance for coding agents

## Local verification evidence

At `8590944ecdb8` the weekly resolution was mentioned without its time,
skip handling or failure report. The declaration landed in `9793b72`. Its
schedule, matrix and `ci-ok` success checks were compared with the
workflow on Linux. Both the strict declaration check and
`python3 scripts/check_doc_links.py` exited 0 on nine tracked Markdown
files, with no tracked changes during either run. Only documentation changed,
so no hosted run or live schedule was exercised by that change.

Scheduled CI run `49423681236` at `9793b72` concluded `success`; `ci-ok`
reported all four upstream jobs succeeded. Its pytest summaries:

| Cell | Passed | Skipped |
|---|---|---|
| ubuntu 3.12, 3.13, 3.14 | 4359 | 115 |
| macOS 3.13 | 4356 | 118 |
| Windows 3.13 | 4319 | 155 |
| floors | 4358 | 116 |

The run started about 18 hours after its 06:00 UTC slot. The hosted log
has no skip reasons. Skip reasons were read from a local
`uv run pytest -rs` at `9793b72`, on Linux with Python 3.13.18 and
uv 0.13.7. Of its 116 skips, 110 were live tests and 4 were route
tests that do not apply to a provider. One was the Windows creation-mode
measurement, and one a fork test this LiteLLM cannot exercise. Platform
extras are attributed from the tests' skip markers.

That local run exited 1, so it is skip evidence only. Two tests in
`tests/logging/test_delivery.py` failed on subprocess deadlines with a host
load average near 47. An isolated rerun of that file failed six different
tests. The hosted cells passed the same tests.
