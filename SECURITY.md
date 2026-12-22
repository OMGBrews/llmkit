# Security policy

How to report a security vulnerability in `llmkit` and which versions receive
fixes. Read this before filing a security issue.

## Reporting a vulnerability

Please **do not** open a public issue for security problems.

Report privately through GitHub's
[private vulnerability reporting](https://github.com/OMGBrews/llmkit/security/advisories/new)
(the **Security** tab → **Report a vulnerability**). This opens a private
advisory shared with the reporter, maintainers, and invited collaborators.

Include affected versions, reproduction steps, and the potential impact. Use
sanitized examples rather than live credentials or sensitive prompts.

This is a small, best-effort project. There is no formal SLA, but reports are
taken seriously and acknowledged as soon as practical.

## Scope

`llmkit` is a thin client layer that runs in your application's process, not a
network service. The most security-relevant surfaces are:

- **Provider API keys** passed through `LLMClientConfig` are held in configuration
  and provider objects in your process and passed to the provider transport.
- **The default log sink** (`LocalYamlLogSink`) is on by default and writes
  what each call attempt asked and answered to local files, in full and
  without redaction: the prompt with its system turns, tool results and
  multimodal parts (inline base64 images and files verbatim), the tool
  definitions offered and the tool calls returned with their arguments, a
  per-dispatch `requests` copy of the messages sent (including rejected
  answers that repairs send back), each structured round's validation errors
  (`requests[].outcome`, whose `msg` repeats a custom validator's message
  verbatim, and whose `msg` or `loc` can repeat a value or key that pydantic
  quotes from the answer, such as a union tag or a forbidden extra key, though
  never the answer as a whole), the answer, `partial_text`, and error
  text, which can quote what the provider sent. An inline image is stored at least
  twice per attempt, so images multiply file size, unless the sink is built
  with [`max_inline_blob_bytes`](README.md#limiting-inline-images-and-files-max_inline_blob_bytes),
  which writes a marker (media type, decoded size and sha256) in place of
  each larger base64 `data:` URL in the message fields. The marker's hash
  still identifies a file whose contents an attacker can guess. Treat the files as
  sensitive. Call `configure_llm_logging(None)`, or set `LLMKIT_LOG=off` in the
  environment, to disable the default sink, give it a
  [`transform`](README.md#redacting-records-transform) that redacts or skips
  records before they are written, or use a
  [custom sink](README.md#write-your-own-logsink) to control what is stored.
  An unrecognised `LLMKIT_LOG` value also disables it. See
  [where the logs go](README.md#where-the-logs-go) for directory selection.
  On POSIX, the sink creates the leaf log directory with mode `0o700` and new
  log files with mode `0o600`; parent directories and pre-existing files are
  not covered by this creation-mode guarantee. Existing directory permissions
  are preserved, but a shared directory alone does not grant other users read
  access to new log files. At the project-root default directory, the sink
  seeds a `.gitignore` when the directory has none, whoever created the
  directory, to reduce accidental commits; this is best effort, does not
  untrack files already committed, and does not prevent forced staging.
  In every directory it writes records to, the sink also writes a short
  reader's guide, `README.md`, created with mode `0o600` like the log files.
  It holds no call data, only a description of the record format. The sink
  replaces it only when its first line is llmkit's marker naming an older
  record format, and never touches a `README.md` without that marker.
  When that project folder cannot hold files (a file in its way, a read-only
  project, a deleted current directory), the default sink writes to the
  per-user state directory instead, with one WARNING naming the per-user
  directory and either the project folder it could not use or, for a deleted
  current directory, that the current directory is unavailable: records can
  then leave the project tree. The same `0o700` and `0o600`
  creation modes apply there, no `.gitignore` is seeded, and the directory
  is shared with every other process that logs there. On Windows, processes
  writing to one directory at the same moment can overwrite each other's
  `index.jsonl` lines (the per-call YAML files are unaffected), so do not
  treat a shared index there as a complete record of calls; see
  [retention](README.md#retention-bounded-by-default). Set `LLMKIT_LOG_DIR`
  or pass `log_dir=` to keep records in a location you chose; those never
  fall back.
- **Log retention** defaults to 30 days. With age retention enabled, the sink
  rotates `index.jsonl` when its oldest valid call start reaches 24 hours.
  Generations age out from their last append, so error excerpts can outlive
  their YAML records and typically last up to about 31 days by default.
  Cleanup runs after successful writes at most once per hour per sink.
  Inactivity, failures and concurrent appends can delay it indefinitely.
  Use your own cleanup policy for a fixed deletion deadline. The sink keeps
  the reader's guide and removes only [generated names](README.md#retention-bounded-by-default).
  `retention_days=None` or an invalid `LLMKIT_LOG_RETENTION_DAYS` without
  an explicit override disables age rotation and deletion.
  `max_index_bytes=None` disables only size rotation.
- **Response caches** are opt-in and can contain sensitive responses. The host
  application and its [cache store](README.md#write-your-own-store) own access
  controls, tenant isolation, and expiry. Log permissions and retention do not
  apply to cached copies.

## Supported versions

Only the latest released version receives fixes.
