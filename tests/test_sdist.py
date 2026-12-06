"""What the source archive of ``runsim`` carries.

A checkout can hold files that are not for publication, and some of them are kept out of git only
through ``.git/info/exclude``, which the build backend does not read. A source archive built by
hand from such a checkout carried them. So the archive is an allowlist, set in ``pyproject.toml``:
a new file or directory stays out until it is named there.

Each test builds the archive into a temporary directory. Nothing is uploaded.
"""

from __future__ import annotations

import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent

#: Everything allowed at the top of the archive. The build backend adds ``PKG-INFO`` and
#: ``.gitignore`` itself.
ALLOWED = {
    ".gitignore",
    "AGENTS.md",
    "CHANGELOG.md",
    "LICENSE",
    "PKG-INFO",
    "README.md",
    "THIRD_PARTY.md",
    "examples",
    "pyproject.toml",
    "runsim",
    "runsim.sh",
    "simulators",
    "tests",
}


@pytest.fixture(scope="module")
def archived(tmp_path_factory: pytest.TempPathFactory) -> list[str]:
    """The paths in a freshly built source archive, without its top directory."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not installed")
    out = tmp_path_factory.mktemp("sdist")
    built = subprocess.run(
        [uv, "build", "--sdist", "--out-dir", str(out), str(ROOT)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    (archive,) = out.glob("*.tar.gz")
    with tarfile.open(archive) as tar:
        return [name.split("/", 1)[1] for name in tar.getnames()]


def test_the_archive_takes_only_what_is_named(archived: list[str]) -> None:
    assert {name.split("/")[0] for name in archived} - ALLOWED == set()


def test_the_archive_carries_the_package_its_tests_and_its_notices(archived: list[str]) -> None:
    wanted = {
        "runsim/__init__.py",
        "tests/test_sdist.py",
        "AGENTS.md",
        "CHANGELOG.md",
        "LICENSE",
        "README.md",
        "THIRD_PARTY.md",
    }
    assert wanted - set(archived) == set()
