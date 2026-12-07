"""The contributor command checks imports in the selected, not discovered, venv.

Use real basedpyright and two disposable environments. A conflicting declaration
in .venv makes selecting the wrong interpreter fail a real assignment check.
Tooling comes from the test process's environment without downloads or installs.
"""

import os
import shutil
import subprocess
import sysconfig
import venv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def make_environment(directory: Path, value_type: str) -> None:
    venv.EnvBuilder(with_pip=False).create(directory)
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    purelib = Path(
        subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    # Make the installed checker and node runtime importable. This does not
    # share the conflicting fixture module, which lives only in each new venv.
    _ = (purelib / "checker-tools.pth").write_text(sysconfig.get_path("purelib") + "\n")
    _ = (purelib / "environment_selection_fixture.pyi").write_text(f"value: {value_type}\n")


@pytest.mark.parametrize("selected", [None, ".venv-linux"])
def test_documented_command_uses_selected_environment(tmp_path: Path, selected: str | None) -> None:
    uv = shutil.which("uv")
    assert uv is not None, "uv is required for the documented contributor command"
    project = tmp_path / "project with spaces"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    _ = shutil.copy2(ROOT / "scripts/typecheck.py", scripts / "typecheck.py")
    # Exercise the actual config too: restoring its old venv keys must fail.
    _ = shutil.copy2(ROOT / "pyrightconfig.json", project / "pyrightconfig.json")
    _ = (project / "pyproject.toml").write_text(
        '[project]\nname = "environment-selection-fixture"\nversion = "0.0.0"\n'
    )
    source = project / "src"
    source.mkdir()
    _ = (source / "selection.py").write_text(
        "from environment_selection_fixture import value\nresult: str = value\n"
    )
    (project / "tests").mkdir()
    correct = selected or ".venv"
    wrong = ".venv" if selected else ".venv-linux"
    make_environment(project / correct, "str")
    make_environment(project / wrong, "int")
    env = os.environ.copy()
    for variable in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "UV_PROJECT_ENVIRONMENT"):
        _ = env.pop(variable, None)
    if selected is not None:
        env["UV_PROJECT_ENVIRONMENT"] = selected
    command = [uv, "run", "--no-sync", "--offline", "python", "scripts/typecheck.py"]
    good = subprocess.run(command, cwd=project, env=env, capture_output=True, text=True)
    assert good.returncode == 0, good.stdout + good.stderr
    assert "0 errors" in good.stdout

    env["UV_PROJECT_ENVIRONMENT"] = wrong
    bad = subprocess.run(command, cwd=project, env=env, capture_output=True, text=True)
    assert bad.returncode != 0, bad.stdout + bad.stderr
    assert "reportAssignmentType" in bad.stdout, bad.stdout + bad.stderr
