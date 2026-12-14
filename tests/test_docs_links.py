"""The pages in ``docs/`` are reachable, and what points at them points at a file.

The documentation left the repository once and its links went with it. Prose cannot be tested,
but a link can: every relative link in a tracked Markdown file has to name a file that exists,
and every ``docs/<page>.md`` a docstring mentions has to be there. External links are not fetched.

``README.md`` is also the front page on PyPI, where a relative link leads nowhere. It links to
the repository's files by their full address, and those addresses are checked like relative ones.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent

#: The pages, and one place each has to be linked from.
PAGES = {
    "docs/adapters.md": "README.md",
    "docs/agent-layer.md": "docs/agent-tools.md",
    "docs/agent-tools.md": "README.md",
    "docs/optimization-setup.md": "README.md",
    "docs/optimization-strategy.md": "README.md",
}

#: Digests of the words that published files may not hold: the names of the people behind the
#: reference objectives, which no objective, page or comment is named after. Kept as digests
#: so that this file does not hold them either.
WITHHELD = frozenset({"705301a7ca4c57fd", "fc3d132df3f217bf", "feb1bc9920bce272"})

#: How a page that is read outside the repository links to a file inside it.
REPOSITORY_FILES = "https://github.com/rmanasipov/runsim/blob/main/"

_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")
_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
_DOC_PATH = re.compile(r"docs/[\w-]+\.md")


def _tracked(*patterns: str) -> list[Path]:
    """Files git tracks, plus new ones it does not ignore. Empty outside a git checkout."""
    done = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", *patterns],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        return []
    return [ROOT / line for line in done.stdout.splitlines() if (ROOT / line).is_file()]


def _relative_links(page: Path) -> list[str]:
    links = []
    for target in _LINK.findall(page.read_text(encoding="utf-8")):
        if "://" in target or target.startswith(("#", "mailto:")):
            continue
        links.append(target.split("#")[0])
    return [link for link in links if link]


def _repository_links(page: Path) -> list[str]:
    """The repository files a page links to by full address, as paths from the root."""
    targets = _LINK.findall(page.read_text(encoding="utf-8"))
    paths = [
        t[len(REPOSITORY_FILES) :].split("#")[0] for t in targets if t.startswith(REPOSITORY_FILES)
    ]
    return [path for path in paths if path]


def test_the_readme_links_by_full_address() -> None:
    """PyPI shows the README and resolves no relative link, so it has none."""
    assert _relative_links(ROOT / "README.md") == []


def test_every_full_address_of_a_repository_file_names_a_file() -> None:
    pages = _tracked("*.md")
    if not pages:
        pytest.skip("not a git checkout")
    broken = [
        f"{page.relative_to(ROOT)} -> {path}"
        for page in pages
        for path in _repository_links(page)
        if not (ROOT / path).exists()
    ]
    assert not broken, broken


def test_every_relative_link_in_a_markdown_file_names_a_file() -> None:
    pages = _tracked("*.md")
    if not pages:
        pytest.skip("not a git checkout")
    broken = [
        f"{page.relative_to(ROOT)} -> {link}"
        for page in pages
        for link in _relative_links(page)
        if not (page.parent / link).exists()
    ]
    assert not broken, broken


@pytest.mark.parametrize("page", sorted(PAGES))
def test_each_page_exists_and_is_linked_from_where_a_reader_starts(page: str) -> None:
    if not (ROOT / ".git").exists():
        # The source archive carries these tests and not docs/ or the agent package.
        pytest.skip("not a git checkout")
    assert (ROOT / page).is_file(), f"{page} is missing"
    source = ROOT / PAGES[page]
    targets = {(source.parent / link).resolve() for link in _relative_links(source)}
    targets |= {(ROOT / path).resolve() for path in _repository_links(source)}
    assert (ROOT / page).resolve() in targets, f"{PAGES[page]} does not link to {page}"


def test_a_page_a_docstring_names_is_there() -> None:
    sources = _tracked("runsim/*.py")
    if not sources:
        pytest.skip("not a git checkout")
    named = {
        (str(source.relative_to(ROOT)), path)
        for source in sources
        for path in _DOC_PATH.findall(source.read_text(encoding="utf-8"))
    }
    missing = sorted(
        f"{source} names {path}" for source, path in named if not (ROOT / path).is_file()
    )
    assert not missing, missing
    assert {path for _, path in named} >= {
        "docs/optimization-setup.md",
        "docs/optimization-strategy.md",
    }, "the two modules that explain themselves in a page should say which"


def test_no_published_file_holds_a_withheld_name() -> None:
    files = _tracked("*.py", "*.md", "*.toml", "*.sh", "*.yml", "*.yaml", "*.txt", "*.cfg")
    if not files:
        pytest.skip("not a git checkout")
    found = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        words = {word.lower() for word in _WORD.findall(text)}
        if any(hashlib.sha256(word.encode()).hexdigest()[:16] in WITHHELD for word in words):
            found.append(str(path.relative_to(ROOT)))
    assert not found, found
