"""
The measured history a deck carries in ``WCONHIST`` (producers) and ``WCONINJH`` (injectors), read as observed rows.

**Reading.** :func:`runsim.adapters.deck.parse` refuses keywords it does not know, and a deck made for a history match is full of them (``GRIDOPTS``,
``EQUALS``, ``GRUPTREE``, ``WRFTPLT``, ``VFPPROD``, a grid of millions of numbers in an included file). So this module has a reader of its own, for
this one purpose. Before ``SCHEDULE`` it looks only at the first word of each line (``START``, the unit flags ``METRIC``/``FIELD``/``LAB``,
``INCLUDE``, ``SCHEDULE``) and tokenises nothing else, so a big grid is never tokenised. From ``SCHEDULE`` on it tokenises, and reads a keyword it
does not know as records up to an empty ``/`` (the usual form of a list), with a short table of keywords that have one record or none (``TSTEP``,
``RPTSCHED``, ``TUNING``, ...). A keyword that has no empty record to end it (``VFPPROD``) ends where the next keyword of the schedule begins.
INCLUDE files are followed, with the same ``can_read`` rule as the whitelist reader (a file the caller may not read is skipped); an included file that
is missing is an error inside the schedule and ignored before it. START (default 1 JAN 1983), DATES and TSTEP follow ``deck.py``.

**Timing.** The row at a date holds the controls in force *before* the keywords that follow that date: the controls of the step that ended on it,
which is what a simulator reports at that date (and what Eclipse reports as ``WOPRH``/``WBHPH``). There is no row at the start date and none after
the last date.

**Where the history ends.** A later ``WCONPROD``, ``WCONINJE``, or a ``WELOPEN`` that shuts or stops the well, removes the well's history; so does a
``WCONHIST``/``WCONINJH`` record whose status is not ``OPEN``. No observed row is made for a well after that.

**What the history imposes** (``controlled``, the pairs a misfit cannot match because the simulation is made to reproduce them): by the control mode
of the record. ``WCONHIST`` ``ORAT`` imposes ``WOPR``, ``WRAT`` ``WWPR``, ``GRAT`` ``WGPR``, ``BHP`` ``WBHP`` (the mode defaults to ``ORAT``); ``LRAT``,
``RESV`` and other modes impose no single phase rate, so nothing is marked and the water cut stays matchable. ``WCONINJH`` imposes the injected
rate (``WWIR``/``WGIR``), or ``WBHP`` when its control mode is ``BHP``. A field left to its default gives no row and is never marked.

Values are kept as written in the deck (``unit_system`` says which units that is); nothing is converted here. Fields used: ``WCONHIST`` well,
status, mode, oil rate, water rate, gas rate, (VFP, ALQ, THP), BHP; ``WCONINJH`` well, phase, status, rate, BHP, (THP, VFP, three fractions), mode.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from runsim.adapters.deck import MONTHS, DeckError, _alpha, _fields, _numbers, _Tok, _tokenize

__all__ = [
    "HistoryRead",
    "Keyword",
    "QUANTITIES",
    "keywords",
    "read_date",
    "read_history",
    "start_of",
    "walk",
]

QUANTITIES = ("WOPR", "WWPR", "WGPR", "WBHP", "WWIR", "WGIR")
_PRODUCER = ("WOPR", "WWPR", "WGPR", "WBHP")  # WCONHIST fields 4, 5, 6 and 10
_INJECTED = {"WATER": "WWIR", "WAT": "WWIR", "GAS": "WGIR"}  # an oil injector has no quantity here
_PRODUCER_MODE = {
    "ORAT": "WOPR",
    "WRAT": "WWPR",
    "GRAT": "WGPR",
    "BHP": "WBHP",
}  # what a mode imposes; LRAT, RESV, ... impose no single quantity
_OFF = ("SHUT", "STOP")  # the statuses of WELOPEN that end a well's history
_UNITS = ("METRIC", "FIELD", "LAB")

Item = tuple[str, list[list[_Tok]]]

# keywords of the schedule that are not a list ended by an empty record
_ONE_RECORD = {
    "TSTEP",
    "RPTSCHED",
    "RPTRST",
    "NEXTSTEP",
    "TUNINGDP",
    "MESSAGES",
    "DRSDT",
    "DRVDT",
    "EXTRAPMS",
    "NUPCOL",
    "NSTACK",
    "WSEGITER",
    "OUTSOL",
}
_THREE_RECORDS = {"TUNING"}
_NO_RECORD = {
    "NOECHO",
    "ECHO",
    "RPTONLY",
    "RPTONLYO",
    "SKIPREST",
    "ENDSKIP",
    "SKIP",
    "ENDACTIO",
    "ENDPYAC",
}
_SKIPPED_BLOCK = {
    "ACTIONX": "ENDACTIO",
    "PYACTION": "ENDPYAC",
}  # everything up to the closing keyword is not read
_LISTS = {
    "DATES",
    "WELSPECS",
    "COMPDAT",
    "WCONHIST",
    "WCONINJH",
    "WCONPROD",
    "WCONINJE",
    "WELOPEN",
    "GRUPTREE",
    "WTEST",
    "WRFTPLT",
    "VFPPROD",
    "VFPINJ",
}
_KNOWN = (
    _ONE_RECORD | _THREE_RECORDS | _NO_RECORD | set(_SKIPPED_BLOCK) | _LISTS | {"INCLUDE", "END"}
)  # where a list with no closing empty record ends


@dataclass
class HistoryRead:
    rows: list[dict] = field(default_factory=list)  # {date: "YYYY-MM-DD", well, quantity, value}
    controlled: set[tuple[str, str]] = field(
        default_factory=set
    )  # (well, quantity) the history imposes on the simulation
    unit_system: str = "metric"  # metric | field | lab, as the deck declares it


def read_history(
    path: str | Path, *, can_read: Callable[[Path], bool] | None = None
) -> HistoryRead:
    """The ``WCONHIST``/``WCONINJH`` history of the deck at ``path``. ``DeckError`` for a deck the reader cannot read.
    ``can_read`` is asked about every INCLUDE file and one it refuses is skipped."""
    items = walk(path, can_read=can_read)
    unit = next((u.lower() for u in _UNITS if any(k == u for k, _ in items)), "metric")
    start = start_of(items)

    wells: list[str] = []  # in the order the deck names them (WELSPECS, then the history records)
    state: dict[tuple[str, str], float] = {}
    out = HistoryRead(unit_system=unit)
    now = start

    def known(pattern: str) -> list[str]:
        if "*" in pattern or "?" in pattern:
            return [w for w in wells if fnmatch.fnmatchcase(w, pattern)]
        return [pattern]

    def seen(well: str) -> None:
        if well not in wells:
            wells.append(well)

    def forget(well: str) -> None:
        for q in QUANTITIES:
            state.pop((well, q), None)

    def advance(to: datetime) -> None:
        """Move to a date. The row at it is the state before the keywords that follow it."""
        nonlocal now
        if to.date() != now.date():
            order = {w: i for i, w in enumerate(wells)}
            for (well, quantity), value in sorted(
                state.items(), key=lambda kv: (order[kv[0][0]], QUANTITIES.index(kv[0][1]))
            ):
                out.rows.append(
                    {
                        "date": to.date().isoformat(),
                        "well": well,
                        "quantity": quantity,
                        "value": value,
                    }
                )
        now = to

    for kw, recs in items:
        if kw == "WELSPECS":
            for rec in recs:
                f = _fields(rec, 1)
                if f[0] is not None:
                    seen(f[0].text)
        elif kw == "DATES":
            for rec in recs:
                advance(_date(rec, "DATES"))
        elif kw == "TSTEP":
            for days in _numbers(recs[0], "TSTEP") if recs else []:
                advance(now + timedelta(days=float(days)))
        elif kw == "WCONHIST":
            for rec in recs:
                f = _fields(rec, 10)
                if f[0] is None:
                    continue
                values = dict(
                    zip(_PRODUCER, (_value(f[i], kw) for i in (3, 4, 5, 9)), strict=True)
                )
                mode = f[2].text.upper() if f[2] is not None else "ORAT"
                is_open = f[1] is None or f[1].text.upper() == "OPEN"
                for well in known(f[0].text):
                    seen(well)
                    forget(well)
                    if not is_open:
                        continue
                    for q, v in values.items():
                        if v is not None:
                            state[(well, q)] = v
                    imposed = _PRODUCER_MODE.get(mode)
                    if imposed is not None and values[imposed] is not None:
                        out.controlled.add((well, imposed))
        elif kw == "WCONINJH":
            for rec in recs:
                f = _fields(rec, 12)
                if f[0] is None:
                    continue
                phase = _INJECTED.get(f[1].text.upper()) if f[1] is not None else None
                rate, bhp = _value(f[3], kw), _value(f[4], kw)
                mode = f[11].text.upper() if f[11] is not None else "RATE"
                is_open = f[2] is None or f[2].text.upper() == "OPEN"
                for well in known(f[0].text):
                    seen(well)
                    forget(well)
                    if not is_open:
                        continue
                    if phase is not None and rate is not None:
                        state[(well, phase)] = rate
                    if bhp is not None:
                        state[(well, "WBHP")] = bhp
                    if mode == "RATE" and phase is not None and rate is not None:
                        out.controlled.add((well, phase))
                    elif mode == "BHP" and bhp is not None:
                        out.controlled.add((well, "WBHP"))
        elif kw in ("WCONPROD", "WCONINJE"):
            for rec in recs:
                f = _fields(rec, 1)
                if f[0] is not None:
                    for well in known(f[0].text):
                        forget(well)
        elif kw == "WELOPEN":
            for rec in recs:
                f = _fields(rec, 2)
                if f[0] is not None and f[1] is not None and f[1].text.upper() in _OFF:
                    for well in known(f[0].text):
                        forget(well)
    return out


# ── the reader ────────────────────────────────────────────────────────────────


class _Walk:
    """The ``(keyword, records)`` pairs of a deck that matter here, INCLUDE files followed, in order. ``START``, the unit flags and ``SCHEDULE`` come
    from a scan of the lines before the schedule; the schedule is tokenised."""

    def __init__(self, can_read: Callable[[Path], bool] | None) -> None:
        self.can_read = can_read
        self.schedule = False  # SCHEDULE has been met
        self.ended = False  # END has been met

    def file(self, path: Path, seen: tuple[Path, ...]) -> Iterator[Item]:
        path = path.resolve()
        if path in seen:
            raise DeckError(f"INCLUDE loop at {path.name}")
        try:
            text = path.read_text(errors="replace")  # comments in real decks are often latin-1
        except OSError as exc:
            raise DeckError(f"cannot read {path}: {exc.strerror}") from exc
        if self.schedule:
            yield from self.tokens(_tokenize(text), path, seen)
        else:
            yield from self.header(text, path, seen)

    def include(self, path: Path, name: str, seen: tuple[Path, ...]) -> Iterator[Item]:
        target = path.parent / name
        if self.can_read is not None and not self.can_read(target):
            return
        if (
            not self.schedule and not target.is_file()
        ):  # a file of the grid or the properties that is not there does not matter
            return
        yield from self.file(target, (*seen, path))

    def header(self, text: str, path: Path, seen: tuple[Path, ...]) -> Iterator[Item]:
        lines = text.splitlines()
        i = 0
        while i < len(lines):
            stripped = lines[i].lstrip()
            i += 1
            if (
                not stripped or not stripped[0].isalpha()
            ):  # a comment, a number, a blank line: the data of a keyword is not looked at
                continue
            word = re.match(r"\w+", stripped).group().upper()  # type: ignore[union-attr]
            if word == "TITLE":
                i += 1  # its free text is the next line
            elif word in _UNITS:
                yield word, []
            elif word == "START":
                rec, i = _record_in_lines(lines, i - 1)
                if len(rec) >= 3:
                    yield "START", [rec]
            elif word == "INCLUDE":
                rec, i = _record_in_lines(lines, i - 1)
                if rec:
                    yield from self.include(path, rec[0].text, seen)
                    if self.schedule:  # the included file had the SCHEDULE keyword: the rest of this one is schedule
                        yield from self.tokens(_tokenize("\n".join(lines[i:])), path, seen)
                        return
            elif word == "SCHEDULE":
                self.schedule = True
                yield "SCHEDULE", []
                yield from self.tokens(_tokenize("\n".join(lines[i:])), path, seen)
                return

    def tokens(self, toks: list[_Tok], path: Path, seen: tuple[Path, ...]) -> Iterator[Item]:
        for kw in keywords(toks):
            if self.ended:  # an included file ended the deck
                return
            if kw.name == "INCLUDE":
                if kw.records and kw.records[0]:
                    yield from self.include(path, kw.records[0][0].text, seen)
            elif kw.name == "END":
                self.ended = True
                return
            elif kw.name in _SKIPPED_BLOCK or kw.name in _NO_RECORD:
                continue
            else:
                yield kw.name, kw.records


@dataclass
class Keyword:
    """A keyword of the schedule as :func:`keywords` splits it: its name, the index of its token, its records (an empty record that ends a list
    is not one of them), the index of each record's first token and of the slash that closes it (``len(toks)`` when the tokens ran out first),
    and the index of the first token after the keyword."""

    name: str
    at: int
    records: list[list[_Tok]]
    spans: list[tuple[int, int]]
    end: int


def keywords(toks: list[_Tok]) -> Iterator[Keyword]:
    """The schedule's tokens split into keywords by the lenient rules of this module (see the module notes). Stray numbers and slashes are
    passed over; ``INCLUDE`` has its one record, ``END`` none, and a skipped block (``ACTIONX`` ... ``ENDACTIO``) is one keyword with no records."""
    i, n = 0, len(toks)
    while i < n:
        tok = toks[i]
        at = i
        i += 1
        if not _alpha(tok):  # a stray number or slash
            continue
        kw = tok.text.upper()
        recs: list[list[_Tok]] = []
        spans: list[tuple[int, int]] = []

        def take() -> list[_Tok]:
            nonlocal i
            first = i
            rec, i = _record(toks, i)
            spans.append((first, i - 1 if i - 1 >= first and toks[i - 1].is_slash else n))
            return rec

        if kw == "INCLUDE":
            recs.append(take())
        elif kw == "END" or kw in _NO_RECORD:
            pass
        elif kw in _SKIPPED_BLOCK:
            while i < n and not (_alpha(toks[i]) and toks[i].text.upper() == _SKIPPED_BLOCK[kw]):
                i += 1
            i = min(i + 1, n)
        elif kw in _THREE_RECORDS:
            for _ in range(3):
                recs.append(take())
        elif kw in _ONE_RECORD:
            recs.append(take())
        else:
            while i < n and not (_alpha(toks[i]) and toks[i].text.upper() in _KNOWN):
                rec = take()
                if not rec:
                    break
                recs.append(rec)
            if len(spans) > len(recs):  # the empty record that ended the list is not a record
                spans.pop()
        yield Keyword(kw, at, recs, spans, i)
        if kw == "END":
            return


def walk(path: str | Path, *, can_read: Callable[[Path], bool] | None = None) -> list[Item]:
    """The ``(keyword, records)`` pairs this module reads from the deck at ``path``: ``START`` and the unit flags from before ``SCHEDULE``,
    then ``SCHEDULE`` and every keyword of the schedule, INCLUDE files followed. For readers that need the schedule of a deck that
    :func:`runsim.adapters.deck.parse` refuses."""
    return list(_Walk(can_read).file(Path(path), ()))


def start_of(items: list[Item]) -> datetime:
    """The START date of the deck these items come from (1 JAN 1983 when it has none)."""
    for kw, recs in items:
        if kw == "START" and recs:
            return _date(recs[0], "START")
    return datetime(1983, 1, 1)


def read_date(rec: list[_Tok], keyword: str) -> datetime:
    """The date of a ``DATES`` or ``START`` record (``DeckError`` when it is not one)."""
    return _date(rec, keyword)


def _record(toks: list[_Tok], i: int) -> tuple[list[_Tok], int]:
    """The tokens up to the next '/' and the index after it (the end of the tokens ends a record too)."""
    start = i
    while i < len(toks) and not toks[i].is_slash:
        i += 1
    return toks[start:i], min(i + 1, len(toks))


def _record_in_lines(lines: list[str], index: int) -> tuple[list[_Tok], int]:
    """The record after the keyword on ``lines[index]``: its tokens up to the '/', and the index of the first line after it."""
    for upto in range(index + 1, min(index + 11, len(lines)) + 1):
        toks = _tokenize("\n".join(lines[index:upto]))[1:]  # the first token is the keyword
        if any(t.is_slash for t in toks):
            return _record(toks, 0)[0], upto
    return [], index + 1


# ── fields ────────────────────────────────────────────────────────────────────


def _date(rec: list[_Tok], keyword: str) -> datetime:
    f = _fields(rec, 3)
    try:
        return datetime(int(f[2].text), MONTHS[f[1].text.upper()[:3]], int(f[0].text))
    except (AttributeError, KeyError, ValueError) as exc:
        raise DeckError(
            f"{keyword}: cannot read a date from {' '.join(t.text for t in rec)!r}"
        ) from exc


def _value(tok: _Tok | None, keyword: str) -> float | None:
    if tok is None:
        return None
    try:
        return float(tok.text)
    except ValueError as exc:
        raise DeckError(f"{keyword}: cannot read '{tok.text}' as a number") from exc
