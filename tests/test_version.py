"""One version for the three distributions, written the same way everywhere.

Between releases the version carries ``.dev0``: ``0.2.0.dev0`` is the work towards
``0.2.0``, and sorts before it. The release commit drops the suffix and the commit after it
moves to the next number with the suffix back. The rule is in ``AGENTS.md``.

What is checked here is that the places which state a version agree. They did not: the
package metadata said ``0.1.0`` while ``runsim.__version__`` -- which the agent tools report
to their callers -- said ``0.2.0``, and nothing noticed.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

import runsim

ROOT = Path(__file__).resolve().parents[1]

PROJECTS = {
    "runsim": "pyproject.toml",
    "runsim-adapters": "packages/runsim-adapters/pyproject.toml",
    "runsim-agent": "packages/runsim-agent/pyproject.toml",
}

#: ``X.Y.Z`` for a release, ``X.Y.Z.dev0`` for the work towards it. Nothing else.
WRITTEN_AS = re.compile(r"^\d+\.\d+\.\d+(\.dev0)?$")


def declared(project: str) -> str:
    return tomllib.loads((ROOT / PROJECTS[project]).read_text())["project"]["version"]


@pytest.mark.parametrize("project", PROJECTS)
def test_a_version_is_a_release_or_that_release_with_dev0(project):
    assert WRITTEN_AS.match(declared(project)), declared(project)


def test_the_three_distributions_share_one_version():
    versions = {project: declared(project) for project in PROJECTS}
    assert len(set(versions.values())) == 1, versions


def test_runsim_says_what_its_metadata_says():
    assert runsim.__version__ == declared("runsim")


def test_runsim_agent_says_what_its_metadata_says():
    runsim_agent = pytest.importorskip("runsim_agent")
    assert runsim_agent.__version__ == declared("runsim-agent")


def test_the_lock_file_was_updated_with_them():
    """``uv lock`` after changing a version, or the lock names a version that is gone."""
    locked = {
        package["name"]: package.get("version")
        for package in tomllib.loads((ROOT / "uv.lock").read_text())["package"]
        if package["name"] in PROJECTS
    }
    assert locked == {project: declared(project) for project in PROJECTS}
