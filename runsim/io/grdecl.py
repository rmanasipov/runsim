"""Minimal GRDECL / Eclipse-deck text utilities.

Just enough to slice keywords out of a ``.grdecl`` file and to write array
keywords back out in run-length-encoded form. Nothing here tries to be a
general deck parser -- see ``opm-common`` or ``GeoEnergyIO`` for that.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

__all__ = [
    "absolutise_includes",
    "keyword_span",
    "read_keyword",
    "read_deck_keyword",
    "slice_keywords",
    "include_files",
    "format_array",
    "write_keyword",
]


def _keyword_start(text: str, keyword: str) -> re.Match | None:
    """Find KEYWORD on a line of its own (Eclipse array-keyword convention)."""
    return re.search(rf"^[ \t]*{keyword}[ \t]*(?:--.*)?$", text, re.MULTILINE)


def keyword_span(text: str, keyword: str) -> tuple[int, int] | None:
    """Return the (start, end) character span covering ``KEYWORD ... /``.

    ``start`` is the beginning of the keyword line, ``end`` is just past the
    terminating slash. Returns None when the keyword is absent.
    """
    match = _keyword_start(text, keyword)
    if match is None:
        return None
    slash = text.index("/", match.end())
    return match.start(), slash + 1


def read_keyword(path: str | Path, keyword: str) -> np.ndarray | None:
    """Read the numeric payload of an array keyword, expanding ``n*v`` repeats."""
    text = Path(path).read_text()
    match = _keyword_start(text, keyword)
    if match is None:
        return None
    body = text[match.end() : text.index("/", match.end())]

    values: list[float] = []
    for token in body.split():
        if token.startswith("--"):
            continue
        try:
            if "*" in token:
                count, _, value = token.partition("*")
                values.extend([float(value)] * int(count))
            else:
                values.append(float(token))
        except ValueError:
            # Records can mix numbers with flags -- SPECGRID ends in F or T.
            continue
    return np.asarray(values, dtype=float)


def slice_keywords(path: str | Path, keywords: list[str]) -> str:
    """Copy the given keywords out of a GRDECL file verbatim, in file order.

    Copying the raw text (rather than re-formatting the numbers) keeps the
    geometry bit-identical to the source data and is far cheaper than a
    round-trip through floats for a multi-million-value ZCORN.
    """
    text = Path(path).read_text()
    spans = []
    for keyword in keywords:
        span = keyword_span(text, keyword)
        if span is not None:
            spans.append(span)
    spans.sort()
    return "\n".join(text[start:end] for start, end in spans) + "\n"


def format_array(values: np.ndarray, per_line: int = 8, fmt: str = "{:.6g}") -> str:
    """Render an array as Eclipse tokens, collapsing runs into ``n*value``."""
    tokens: list[str] = []
    text_values = [fmt.format(v) for v in values]

    run_value = text_values[0]
    run_length = 1
    for value in text_values[1:]:
        if value == run_value:
            run_length += 1
        else:
            tokens.append(f"{run_length}*{run_value}" if run_length > 1 else run_value)
            run_value, run_length = value, 1
    tokens.append(f"{run_length}*{run_value}" if run_length > 1 else run_value)

    lines = ["  " + " ".join(tokens[i : i + per_line]) for i in range(0, len(tokens), per_line)]
    return "\n".join(lines)


def write_keyword(path: str | Path, keyword: str, values: np.ndarray, **kwargs) -> Path:
    """Write a single array keyword to its own include file."""
    path = Path(path)
    path.write_text(f"{keyword}\n{format_array(values, **kwargs)}\n/\n")
    return path


_INCLUDE = re.compile(r"^[ \t]*INCLUDE[ \t]*(?:--.*)?$", re.MULTILINE)

#: ``INCLUDE`` plus the name on the following line. The keyword line often
#: carries a trailing comment ("-- Generated : Petrel").
#:
#: Quoted and unquoted names need different patterns. A single non-greedy body
#: gets a quoted absolute path wrong -- ``'/data/GRID.INC' /`` matches only
#: ``/data``, because the body stops at the first ``/`` and the closing quote is
#: optional. So: inside quotes, take everything up to the closing quote; without
#: quotes, take a bare name (an unquoted path cannot contain ``/`` anyway, since
#: the parser ends the record there) and require whitespace before the slash.
_INCLUDE_NAME = re.compile(
    r"^[ \t]*INCLUDE[ \t]*(?:--[^\n]*)?\n[ \t]*(?:'([^'\n]+)'[ \t]*|([^\s'/][^\s']*)[ \t]+)/",
    re.MULTILINE,
)


def include_files(deck_path: str | Path) -> list[Path]:
    """Resolve every INCLUDE target in a deck, relative to the deck directory."""
    deck_path = Path(deck_path)
    text = deck_path.read_text(errors="ignore")

    paths: list[Path] = []
    for match in _INCLUDE.finditer(text):
        # The filename is the first non-comment token after the keyword. Do not
        # search for the record's terminating "/" first -- it is indistinguishable
        # from the separators inside a relative path like 'include/GRID.INC'.
        for line in text[match.end() :].splitlines():
            line = line.split("--")[0].strip()
            if not line:
                continue
            if line.endswith("/"):
                line = line[:-1].strip()
            name = line.strip().strip("'\"").strip()
            if name:
                paths.append((deck_path.parent / name).resolve())
            break
    return paths


def absolutise_includes(
    text: str, base_dir: str | Path, *, replace: dict[str, str] | None = None
) -> str:
    """Rewrite every ``INCLUDE`` name to a quoted absolute path.

    A deck written into a new directory -- which is what an optimisation does for
    every candidate -- can no longer resolve a relative ``INCLUDE`` against its
    own location. Rewriting the names against the original deck's directory is
    what lets the copy be written anywhere.

    The quotes are not cosmetic: **an unquoted absolute path is terminated at its
    first** ``/``, and the parser then reads an empty record.

    Args:
        text: The deck text.
        base_dir: The original deck's directory, which relative names resolve against.
        replace: Names to point somewhere else entirely, as ``{name: path}`` --
            for a schedule include that has itself been rewritten, say.

    Returns:
        The text. A name that resolves to nothing is left exactly as it was, so a
        deck that was already broken is not made to look different.
    """
    base = Path(base_dir)
    swap = dict(replace or {})

    def one(match: re.Match) -> str:
        name = (match.group(1) or match.group(2)).strip()
        if name in swap:
            return f"INCLUDE\n  '{swap[name]}' /"
        resolved = Path(name) if Path(name).is_absolute() else base / name
        return f"INCLUDE\n  '{resolved}' /" if resolved.exists() else match.group(0)

    return _INCLUDE_NAME.sub(one, text)


def read_deck_keyword(deck_path: str | Path, keyword: str) -> np.ndarray | None:
    """Read an array keyword from a deck, following its INCLUDE files.

    Only one level of INCLUDE is followed, which is all the decks here use.
    """
    for candidate in [Path(deck_path), *include_files(deck_path)]:
        if not candidate.is_file():
            continue
        values = read_keyword(candidate, keyword)
        if values is not None:
            return values
    return None
