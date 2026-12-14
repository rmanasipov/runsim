"""One version, written the same way in every place that states it.

Between releases the version carries ``.dev0``: ``0.2.0.dev0`` is the work towards
``0.2.0``, and sorts before it. The release commit drops the suffix and the commit after it
moves to the next number with the suffix back. The rule is in ``AGENTS.md``.

What is checked here is that the places which state a version agree: ``pyproject.toml``,
``runsim.__version__`` and ``uv.lock``. They did not once: the package metadata said ``0.1.0``
while ``runsim.__version__`` -- which the agent tools report to their callers -- said ``0.2.0``,
and nothing noticed. For a while there were three distributions and five places; a subpackage
that states a version of its own would be a sixth, so that is checked too.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

import runsim

ROOT = Path(__file__).resolve().parents[1]

#: ``X.Y.Z`` for a release, ``X.Y.Z.dev0`` for the work towards it. Nothing else.
WRITTEN_AS = re.compile(r"^\d+\.\d+\.\d+(\.dev0)?$")

_STATES_A_VERSION = re.compile(r"^__version__\s*=", re.MULTILINE)


def declared() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def test_the_version_is_a_release_or_that_release_with_dev0():
    assert WRITTEN_AS.match(declared()), declared()


def test_runsim_says_what_its_metadata_says():
    assert runsim.__version__ == declared()


def test_the_lock_file_was_updated_with_it():
    """``uv lock`` after changing the version, or the lock names a version that is gone."""
    lock = ROOT / "uv.lock"
    if not lock.is_file():
        pytest.skip("no lock file here: a source archive does not carry one")
    locked = [
        package.get("version")
        for package in tomllib.loads(lock.read_text())["package"]
        if package["name"] == "runsim"
    ]
    assert locked == [declared()]


def test_no_subpackage_states_a_version_of_its_own():
    """``runsim.adapters`` and ``runsim.agent`` are released with runsim, under its number."""
    stated = sorted(
        str(path.relative_to(ROOT))
        for path in (ROOT / "runsim").rglob("*.py")
        if _STATES_A_VERSION.search(path.read_text(encoding="utf-8"))
    )
    assert stated == ["runsim/__init__.py"]
