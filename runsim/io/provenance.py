"""What a stored run needs before it can be called reproducible.

A summary tells you what happened. It does not tell you how to make it happen
again, and the gap is wider than it looks: a case's options plus its control
vector rebuild the deck *only against the code as it was at the time*. Change a
default, a schedule writer or a relative permeability table and the same inputs
produce a different deck, silently.

So four things get recorded, in increasing order of how much they actually
guarantee:

``code``
    Git commit and whether the tree was dirty. Cheap, and useless on its own
    when the tree is dirty -- which during active work it always is.
``environment``
    Simulator name and version, Python, platform.
``inputs``
    The source deck the case was built from, with its hash.
``deck``
    The generated ``.DATA`` text itself, plus a SHA-256 of every file it
    includes. This is the one that carries the guarantee: regenerate, compare,
    and any drift shows up as a mismatch rather than as a quietly different
    answer.
"""

from __future__ import annotations

import hashlib
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

__all__ = ["capture", "deck_fingerprint", "compare_fingerprints", "REPO_STATE"]

#: The include-path form runsim writes: keyword, then a quoted absolute path.
_INCLUDE = re.compile(r"^INCLUDE[^\n]*\n\s*'([^']+)'", re.MULTILINE)


def _git(*args: str) -> str | None:
    """Run a git command in the repo, or return None when git is unavailable."""
    from runsim.config import REPO_ROOT, in_checkout  # noqa: PLC0415

    if not in_checkout():  # site-packages is no repository; git there would answer for another one
        return None
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _sha256(path: Path) -> str:
    """Hash a file in chunks -- some includes are hundreds of megabytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def REPO_STATE() -> dict[str, Any]:  # noqa: N802 -- reads as a constant at call sites
    """Git commit and cleanliness of the runsim checkout."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
        "dirty_files": len(status.splitlines()) if status else 0,
    }


def capture(simulator: Any = None, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Everything about the machine and code that produced a run.

    Args:
        simulator: The simulator used. Its name and version are recorded.
        extra: Anything else worth pinning.
    """
    record: dict[str, Any] = {
        "code": REPO_STATE(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }
    if simulator is not None:
        try:
            record["environment"]["simulator"] = getattr(simulator, "name", str(simulator))
            record["environment"]["simulator_version"] = simulator.version()
        except Exception as exc:  # noqa: BLE001 -- a version probe must not fail a run
            record["environment"]["simulator_version"] = f"unavailable: {exc}"
    if extra:
        record["extra"] = dict(extra)
    return record


def deck_fingerprint(deck: str | Path) -> dict[str, Any]:
    """The deck's own text plus a hash of every file it pulls in.

    The ``.DATA`` is small enough to keep verbatim; its includes are not, so
    they are hashed. Together they pin the entire input.

    Args:
        deck: Path to the generated ``.DATA``.

    Returns:
        ``{"text": ..., "sha256": ..., "includes": {path: sha256}}``. An include
        that cannot be read is recorded as ``None`` rather than omitted, so a
        missing file is visible instead of silently absent.
    """
    deck = Path(deck)
    text = deck.read_text(errors="replace")
    includes: dict[str, str | None] = {}
    for match in _INCLUDE.finditer(text):
        name = match.group(1).strip()
        path = Path(name)
        includes[name] = _sha256(path) if path.is_file() else None
    return {
        "name": deck.name,
        "text": text,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "includes": includes,
    }


def compare_fingerprints(stored: dict[str, Any], rebuilt: dict[str, Any]) -> list[str]:
    """Differences between a stored deck and a freshly generated one.

    Returns:
        One line per difference, empty when the two are identical. Paths are
        compared by basename, because a deck regenerated into a different
        directory refers to the same includes by a different absolute path.
    """
    problems: list[str] = []
    if stored.get("sha256") != rebuilt.get("sha256"):
        problems.append("the .DATA text differs")

    def by_name(fingerprint: dict[str, Any]) -> dict[str, str | None]:
        return {Path(k).name: v for k, v in (fingerprint.get("includes") or {}).items()}

    old, new = by_name(stored), by_name(rebuilt)
    for name in sorted(set(old) | set(new)):
        if name not in old:
            problems.append(f"include added: {name}")
        elif name not in new:
            problems.append(f"include removed: {name}")
        elif old[name] != new[name]:
            problems.append(f"include changed: {name}")
    return problems
