"""What the published archives of ``runsim``, ``runsim-adapters`` and ``runsim-agent`` carry.

A checkout can hold files that are not for publication. Some are kept out of git only through
``.git/info/exclude``, which the build backend does not read. Others are ignored by the
repository's ``.gitignore``, whose patterns the backend applies to the folder it builds, so a
pattern written from the repository root matches nothing inside ``packages/*``. A source archive
built by hand carried local files once, and the ``runsim-adapters`` archives carried the code
that is held back from publication.

So ``runsim``'s archive is an allowlist, set in ``pyproject.toml``, a member names what it leaves
out, and these tests look at what was really built: every top-level name is expected, no archived
file is one that git ignores, the three versions agree, and the three install together from the
built files alone.

Each test builds into a temporary directory. Nothing is uploaded.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent

#: Each distribution: where it is built from, and where its wheel's files live in the checkout.
DISTRIBUTIONS = {
    "runsim": (ROOT, ROOT),
    "runsim_adapters": (
        ROOT / "packages" / "runsim-adapters",
        ROOT / "packages" / "runsim-adapters" / "src",
    ),
    "runsim_agent": (
        ROOT / "packages" / "runsim-agent",
        ROOT / "packages" / "runsim-agent" / "src",
    ),
}

#: Everything allowed at the top of ``runsim``'s source archive. The build backend adds
#: ``PKG-INFO`` and ``.gitignore`` itself.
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

#: The same for every distribution's source archive.
ALLOWED_TOP = {
    "runsim": ALLOWED,
    "runsim_adapters": {
        ".gitignore",
        "LICENSE",
        "PKG-INFO",
        "README.md",
        "native",
        "pyproject.toml",
        "src",
        "tests",
    },
    "runsim_agent": {
        ".gitignore",
        "LICENSE",
        "PKG-INFO",
        "README.md",
        "pyproject.toml",
        "src",
        "tests",
    },
}

_NAME = re.compile(r"^(?P<dist>[a-z_]+)-(?P<version>[0-9][^-]*?)(?:\.tar\.gz|-py3-none-any\.whl)$")


def _parsed(name: str) -> tuple[str, str] | None:
    """``(distribution, version)`` from an archive's file name, or None for another file."""
    match = _NAME.match(name)
    return (match["dist"], match["version"]) if match else None


def _members() -> list[str]:
    """The distributions this tree can build (a source archive of ``runsim`` holds only one)."""
    return [name for name, (source, _) in DISTRIBUTIONS.items() if source.is_dir()]


@pytest.fixture(scope="module")
def dist_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder holding a freshly built source archive and wheel of every distribution."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not installed")
    out = tmp_path_factory.mktemp("dist")
    built = subprocess.run(
        [uv, "build", "--all-packages", "--out-dir", str(out)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert built.returncode == 0, built.stderr
    return out


def _archive(dist_dir: Path, distribution: str, kind: str) -> Path:
    suffix = ".tar.gz" if kind == "sdist" else ".whl"
    (found,) = [
        path
        for path in dist_dir.iterdir()
        if path.name.endswith(suffix) and (_parsed(path.name) or ("", ""))[0] == distribution
    ]
    return found


def _paths(archive: Path) -> list[str]:
    """The files in an archive; a source archive's without its top directory."""
    if archive.name.endswith(".whl"):
        with zipfile.ZipFile(archive) as wheel:
            return wheel.namelist()
    with tarfile.open(archive) as tar:
        return [name.split("/", 1)[1] for name in tar.getnames() if "/" in name]


@pytest.fixture(scope="module")
def archived(dist_dir: Path) -> list[str]:
    """The paths in ``runsim``'s source archive, without its top directory."""
    return _paths(_archive(dist_dir, "runsim", "sdist"))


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


@pytest.mark.parametrize("distribution", list(DISTRIBUTIONS))
def test_every_distribution_is_built_as_a_source_archive_and_a_wheel(
    dist_dir: Path, distribution: str
) -> None:
    if distribution not in _members():
        pytest.skip(f"{distribution} is not in this tree")
    assert _archive(dist_dir, distribution, "sdist").is_file()
    assert _archive(dist_dir, distribution, "wheel").is_file()


@pytest.mark.parametrize("distribution", list(DISTRIBUTIONS))
def test_each_source_archive_takes_only_what_is_named(dist_dir: Path, distribution: str) -> None:
    if distribution not in _members():
        pytest.skip(f"{distribution} is not in this tree")
    top = {name.split("/")[0] for name in _paths(_archive(dist_dir, distribution, "sdist"))}

    assert top - ALLOWED_TOP[distribution] == set()


@pytest.mark.parametrize("kind", ["sdist", "wheel"])
@pytest.mark.parametrize("distribution", list(DISTRIBUTIONS))
def test_every_archive_carries_the_licence(dist_dir: Path, distribution: str, kind: str) -> None:
    """Each distribution is installed on its own, so each one says under what terms."""
    if distribution not in _members():
        pytest.skip(f"{distribution} is not in this tree")
    names = _paths(_archive(dist_dir, distribution, kind))

    if kind == "sdist":
        assert "LICENSE" in names
    else:
        assert [name for name in names if name.endswith(".dist-info/licenses/LICENSE")] != []


@pytest.mark.parametrize("distribution", list(DISTRIBUTIONS))
def test_the_metadata_names_the_licence(dist_dir: Path, distribution: str) -> None:
    """The file says the terms; the field is what an index shows and a tool reads."""
    if distribution not in _members():
        pytest.skip(f"{distribution} is not in this tree")
    with zipfile.ZipFile(_archive(dist_dir, distribution, "wheel")) as wheel:
        (name,) = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
        metadata = wheel.read(name).decode()

    assert re.search(r"^License(-Expression)?: MIT$", metadata, re.MULTILINE), metadata[:400]


@pytest.mark.parametrize("distribution", list(DISTRIBUTIONS))
def test_each_distribution_has_the_same_licence_text(distribution: str) -> None:
    """The two members carry a copy, and a copy that drifts states different terms."""
    source, _ = DISTRIBUTIONS[distribution]
    if not (source / "pyproject.toml").is_file():
        pytest.skip(f"{distribution} is not in this tree")

    assert (source / "LICENSE").read_text() == (ROOT / "LICENSE").read_text()


@pytest.mark.parametrize("kind", ["sdist", "wheel"])
@pytest.mark.parametrize("distribution", list(DISTRIBUTIONS))
def test_no_archive_carries_a_file_that_git_ignores(
    dist_dir: Path, distribution: str, kind: str
) -> None:
    """The held-back streamline code is ignored by git, and so is every local working file."""
    if distribution not in _members():
        pytest.skip(f"{distribution} is not in this tree")
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout, so there is nothing to say which files are ignored")
    source, wheel_root = DISTRIBUTIONS[distribution]
    base = source if kind == "sdist" else wheel_root
    paths = [
        str(base / name)
        for name in _paths(_archive(dist_dir, distribution, kind))
        # Written by the build backend, not taken from the checkout.
        if name not in {".gitignore", "PKG-INFO"} and ".dist-info/" not in name
    ]

    checked = subprocess.run(
        [git, "check-ignore", "--stdin"],
        input="\n".join(paths),
        capture_output=True,
        text=True,
        cwd=ROOT,
    )

    assert checked.returncode in (0, 1), checked.stderr  # 1: none of them is ignored
    ignored = [os.path.relpath(line, ROOT) for line in checked.stdout.splitlines()]
    assert ignored == [], f"{distribution} {kind} carries files git ignores: {ignored[:10]}"


def test_the_archives_carry_one_version(dist_dir: Path) -> None:
    versions = {
        path.name: parsed[1] for path in dist_dir.iterdir() if (parsed := _parsed(path.name))
    }

    assert len(versions) == 2 * len(_members()), sorted(versions)
    assert len(set(versions.values())) == 1, versions


def test_the_three_install_together_from_the_built_files_alone(
    dist_dir: Path, tmp_path: Path
) -> None:
    """``runsim[adapters]`` and ``runsim-agent`` resolve when all three are published.

    The three come from the built files; their third-party dependencies come from the index, so
    this is skipped where the index cannot be reached.
    """
    if set(_members()) != set(DISTRIBUTIONS):
        pytest.skip("this tree does not hold all three distributions")
    uv = shutil.which("uv")
    assert uv is not None  # dist_dir skipped otherwise
    parsed = _parsed(_archive(dist_dir, "runsim", "wheel").name)
    assert parsed is not None
    version = parsed[1]
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    for distribution in DISTRIBUTIONS:
        shutil.copy(_archive(dist_dir, distribution, "wheel"), wheels)

    venv = tmp_path / "venv"
    made = subprocess.run(
        [uv, "venv", str(venv), "--python", sys.executable], capture_output=True, text=True
    )
    assert made.returncode == 0, made.stderr
    python = venv / ("Scripts" if os.name == "nt" else "bin") / "python"
    installed = subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "--find-links",
            str(wheels),
            "--prerelease",
            "allow",
            f"runsim[adapters]=={version}",
            f"runsim-agent=={version}",
        ],
        capture_output=True,
        text=True,
    )
    if installed.returncode != 0 and re.search(
        r"error sending request|dns error|failed to fetch|connect", installed.stderr, re.I
    ):
        pytest.skip("the package index cannot be reached from here")
    assert installed.returncode == 0, installed.stderr

    imported = subprocess.run(
        [
            str(python),
            "-c",
            "import runsim, runsim_adapters, runsim_agent\n"
            "from importlib.metadata import version\n"
            "print(*(version(n) for n in ('runsim', 'runsim-adapters', 'runsim-agent')))",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert imported.returncode == 0, imported.stderr
    assert imported.stdout.split() == [version] * 3
