"""What the published archives of ``runsim`` carry, and what installing them brings.

A checkout can hold files that are not for publication. Some are kept out of git only through
``.git/info/exclude``, which the build backend does not read; others are ignored by
``.gitignore``, like the streamline code that is held back and sits inside the package. A source
archive built by hand carried local files once, and for a while the adapters were a distribution
of their own whose archives carried the held-back code.

So the source archive is an allowlist, set in ``pyproject.toml``, and these tests look at what was
really built: one source archive and one wheel, every top-level name expected, no archived file
one that git ignores, a bare install that needs numpy only, and the extras that make
``runsim.adapters`` and ``runsim.agent`` usable.

Each test builds into a temporary directory. Nothing is uploaded.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent

#: Everything allowed at the top of the source archive. The build backend adds ``PKG-INFO`` and
#: ``.gitignore`` itself.
ALLOWED = {
    ".gitignore",
    "AGENTS.md",
    "CHANGELOG.md",
    "LICENSE",
    "PKG-INFO",
    "README.md",
    "THIRD_PARTY.md",
    "docs",
    "examples",
    "pyproject.toml",
    "runsim",
    "runsim.sh",
    "simulators",
    "tests",
}

#: The extras that make the two subpackages usable, and one package each cannot do without.
EXTRAS = {
    "adapters": "resfo",
    "opendarts": "open-darts",
    "mcp": "fastmcp",
    "agent": "pydantic-ai-slim",
}

#: What an extra installs. ``import runsim`` must import none of it.
OPTIONAL_MODULES = ("scipy", "resfo", "pydantic", "fastmcp", "pydantic_ai", "darts")

_NAME = re.compile(r"^(?P<dist>[a-z_]+)-(?P<version>[0-9][^-]*?)(?:\.tar\.gz|-py3-none-any\.whl)$")


def _parsed(name: str) -> tuple[str, str] | None:
    """``(distribution, version)`` from an archive's file name, or None for another file."""
    match = _NAME.match(name)
    return (match["dist"], match["version"]) if match else None


@pytest.fixture(scope="module")
def dist_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder holding a freshly built source archive and wheel."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not installed")
    out = tmp_path_factory.mktemp("dist")
    built = subprocess.run(
        [uv, "build", "--out-dir", str(out)], capture_output=True, text=True, cwd=ROOT
    )
    assert built.returncode == 0, built.stderr
    return out


def _archive(dist_dir: Path, kind: str) -> Path:
    suffix = ".tar.gz" if kind == "sdist" else ".whl"
    (found,) = [path for path in dist_dir.iterdir() if path.name.endswith(suffix)]
    return found


def _paths(archive: Path) -> list[str]:
    """The files in an archive; a source archive's without its top directory."""
    if archive.name.endswith(".whl"):
        with zipfile.ZipFile(archive) as wheel:
            return wheel.namelist()
    with tarfile.open(archive) as tar:
        return [name.split("/", 1)[1] for name in tar.getnames() if "/" in name]


def _wheel_file(dist_dir: Path, name: str) -> str:
    """One file of the wheel's ``.dist-info``, as text."""
    with zipfile.ZipFile(_archive(dist_dir, "wheel")) as wheel:
        (path,) = [n for n in wheel.namelist() if n.endswith(f".dist-info/{name}")]
        return wheel.read(path).decode()


@pytest.fixture(scope="module")
def archived(dist_dir: Path) -> list[str]:
    """The paths in the source archive, without its top directory."""
    return _paths(_archive(dist_dir, "sdist"))


def test_a_release_is_one_source_archive_and_one_wheel(dist_dir: Path) -> None:
    built = sorted(path.name for path in dist_dir.iterdir() if _parsed(path.name))
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]

    assert built == [f"runsim-{version}-py3-none-any.whl", f"runsim-{version}.tar.gz"]


def test_the_archive_takes_only_what_is_named(archived: list[str]) -> None:
    assert {name.split("/")[0] for name in archived} - ALLOWED == set()


def test_the_archive_carries_the_package_its_tests_and_its_notices(archived: list[str]) -> None:
    wanted = {
        "runsim/__init__.py",
        "runsim/adapters/__init__.py",
        "runsim/agent/__init__.py",
        "simulators/dumux/native/CMakeLists.txt",
        "tests/test_sdist.py",
        "tests/adapters/test_deck.py",
        "tests/agent/test_tools.py",
        "docs/agent-tools.md",
        "AGENTS.md",
        "CHANGELOG.md",
        "LICENSE",
        "README.md",
        "THIRD_PARTY.md",
    }
    assert wanted - set(archived) == set()


def test_the_wheel_is_the_package_with_the_adapters_and_the_agent_layer(dist_dir: Path) -> None:
    names = _paths(_archive(dist_dir, "wheel"))

    assert {"runsim/adapters/eclipse/writer.py", "runsim/agent/mcp/server.py"} <= set(names)
    top = {name.split("/")[0] for name in names}
    assert {name for name in top if not name.endswith(".dist-info")} == {"runsim"}


@pytest.mark.parametrize("kind", ["sdist", "wheel"])
def test_every_archive_carries_the_licence(dist_dir: Path, kind: str) -> None:
    names = _paths(_archive(dist_dir, kind))

    if kind == "sdist":
        assert "LICENSE" in names
    else:
        assert [name for name in names if name.endswith(".dist-info/licenses/LICENSE")] != []


def test_the_metadata_names_the_licence(dist_dir: Path) -> None:
    """The file says the terms; the field is what an index shows and a tool reads."""
    metadata = _wheel_file(dist_dir, "METADATA")

    assert re.search(r"^License(-Expression)?: MIT$", metadata, re.MULTILINE), metadata[:400]


@pytest.mark.parametrize("kind", ["sdist", "wheel"])
def test_no_archive_carries_a_file_that_git_ignores(dist_dir: Path, kind: str) -> None:
    """The held-back streamline code is ignored by git, and so is every local working file."""
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout, so there is nothing to say which files are ignored")
    paths = [
        str(ROOT / name)
        for name in _paths(_archive(dist_dir, kind))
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
    assert ignored == [], f"the {kind} carries files git ignores: {ignored[:10]}"


def test_a_bare_install_needs_numpy_only(dist_dir: Path) -> None:
    """What is required without an extra is what every user pays for."""
    metadata = _wheel_file(dist_dir, "METADATA")
    required = re.findall(r"^Requires-Dist: (.+)$", metadata, re.MULTILINE)

    assert [line for line in required if "extra ==" not in line] == ["numpy"]


@pytest.mark.parametrize("extra", list(EXTRAS))
def test_the_metadata_offers_the_extra(dist_dir: Path, extra: str) -> None:
    metadata = _wheel_file(dist_dir, "METADATA")

    assert re.search(rf"^Provides-Extra: {extra}$", metadata, re.MULTILINE)
    assert re.search(
        rf"^Requires-Dist: {re.escape(EXTRAS[extra])}\b.*extra == '{extra}'",
        metadata,
        re.MULTILINE,
    ), [line for line in metadata.splitlines() if f"'{extra}'" in line]


def test_the_adapters_extra_installs_resfo_and_nothing_else(dist_dir: Path) -> None:
    """An extra installs what the published code imports, and the Eclipse writer imports resfo."""
    metadata = _wheel_file(dist_dir, "METADATA")
    required = re.findall(r"^Requires-Dist: (.+); extra == 'adapters'$", metadata, re.MULTILINE)

    assert [re.split(r"[<>=!~;\s]", line, maxsplit=1)[0] for line in required] == ["resfo"]


def test_no_published_adapter_imports_scipy() -> None:
    """Why the ``adapters`` extra has no scipy. Code that needs it has to bring it to the extra."""
    listed = subprocess.run(
        ["git", "ls-files", "--", "runsim/adapters"], cwd=ROOT, capture_output=True, text=True
    )
    sources = [ROOT / line for line in listed.stdout.splitlines() if line.endswith(".py")]
    if listed.returncode != 0 or not sources:
        pytest.skip("not a git checkout, so there is nothing to say which files are published")
    importing = [
        str(source.relative_to(ROOT))
        for source in sources
        if re.search(r"^\s*(import|from) scipy\b", source.read_text(encoding="utf-8"), re.M)
    ]

    assert importing == [], f"add scipy to the adapters extra: {importing}"


def test_the_wheel_installs_the_mcp_command(dist_dir: Path) -> None:
    assert "runsim-mcp = runsim.agent.mcp:main" in _wheel_file(dist_dir, "entry_points.txt")


def test_importing_runsim_imports_no_extra() -> None:
    """Even where every extra is installed: the cost of an extra is paid by what uses it."""
    code = (
        "import sys, runsim\n"
        f"print(*(name for name in {OPTIONAL_MODULES!r} if name in sys.modules))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)

    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == []


def _pip_install(uv: str, python: Path, wheels: Path, requirement: str) -> None:
    """Install from the built wheel; third-party packages come from the index, or skip."""
    installed = subprocess.run(
        [uv, "pip", "install", "--python", str(python)]
        + ["--find-links", str(wheels), "--prerelease", "allow", requirement],
        capture_output=True,
        text=True,
    )
    if installed.returncode != 0 and re.search(
        r"error sending request|dns error|failed to fetch|connect", installed.stderr, re.I
    ):
        pytest.skip("the package index cannot be reached from here")
    assert installed.returncode == 0, installed.stderr


def test_the_wheel_installs_bare_and_then_with_its_extras(dist_dir: Path, tmp_path: Path) -> None:
    """A bare install is numpy and runsim; ``runsim[adapters,mcp]`` makes the subpackages usable.

    runsim comes from the built wheel; its third-party dependencies come from the index, so this is
    skipped where the index cannot be reached.
    """
    uv = shutil.which("uv")
    assert uv is not None  # dist_dir skipped otherwise
    wheel = _archive(dist_dir, "wheel")
    parsed = _parsed(wheel.name)
    assert parsed is not None
    version = parsed[1]
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    shutil.copy(wheel, wheels)
    venv = tmp_path / "venv"
    made = subprocess.run(
        [uv, "venv", str(venv), "--python", sys.executable], capture_output=True, text=True
    )
    assert made.returncode == 0, made.stderr
    bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")
    python = bin_dir / "python"

    def run(*command: str) -> subprocess.CompletedProcess:
        return subprocess.run(list(command), capture_output=True, text=True, cwd=tmp_path)

    _pip_install(uv, python, wheels, f"runsim=={version}")
    listed = run(uv, "pip", "list", "--python", str(python), "--format", "freeze")
    assert listed.returncode == 0, listed.stderr
    assert sorted(line.split("==")[0] for line in listed.stdout.split()) == ["numpy", "runsim"]
    bare = run(str(python), "-c", "import runsim, runsim.adapters, runsim.agent")
    assert bare.returncode == 0, bare.stderr
    refused = run(str(bin_dir / "runsim-mcp"))
    assert refused.returncode == 2, refused.stderr
    assert "pip install 'runsim[mcp]'" in refused.stderr

    _pip_install(uv, python, wheels, f"runsim[adapters,mcp]=={version}")
    usable = run(
        str(python), "-c", "import runsim.adapters.eclipse.writer, runsim.agent.mcp.server"
    )
    assert usable.returncode == 0, usable.stderr
    served = run(str(bin_dir / "runsim-mcp"), "--help")
    assert served.returncode == 0, served.stderr
    assert "usage: runsim-mcp" in served.stdout
