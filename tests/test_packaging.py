from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).parents[1]
FORBIDDEN_PIN_RE = re.compile(r"(?:===|==|~=|<=|<)")


def test_runtime_dependencies_are_unpinned_and_solvax_is_required() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    dependencies = project["dependencies"]
    names = {re.split(r"[ ;<>=!~]", dependency, maxsplit=1)[0] for dependency in dependencies}

    assert "solvax" in names
    assert "solvax>=0.44.1" in dependencies
    assert "matplotlib" in names
    for dependency in dependencies:
        package = dependency.split(";", maxsplit=1)[0].strip()
        assert not FORBIDDEN_PIN_RE.search(package), dependency


def test_import_mhx_loads_solvax_guards() -> None:
    subprocess.run(
        [sys.executable, "-c", "import sys, mhx; assert 'solvax' in sys.modules"],
        check=True,
        timeout=60,
    )


def test_optional_dependencies_have_three_clear_groups() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]

    assert set(extras) == {"dev", "docs", "research"}
    # The dev group must pull the docs toolchain so one install covers CI.
    assert "mhx[docs]" in extras["dev"]
    assert "sphinx-book-theme" in extras["docs"]
