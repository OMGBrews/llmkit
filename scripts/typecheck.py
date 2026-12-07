"""Run basedpyright against the interpreter selected by ``uv run``.

Explicit selection prevents basedpyright's automatic .venv discovery from
overriding a differently named project environment. All extra arguments are
forwarded to basedpyright, for example a file path for a scoped check.
"""

import subprocess
import sys


def main() -> int:
    return subprocess.call(
        [sys.executable, "-m", "basedpyright", "--pythonpath", sys.executable, *sys.argv[1:]]
    )


if __name__ == "__main__":
    raise SystemExit(main())
