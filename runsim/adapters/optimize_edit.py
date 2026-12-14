"""
Deck edits for an optimisation: what a deck offers (its injectors, its schedule cut into periods, its regions) and text-level edits that set
injection rates per period and multiply (or add to) porosity and permeability by layer or region.

**Reading** (:func:`injectors`, :func:`periods`, :func:`regions`, :func:`read_region_arrays`) does not use :func:`runsim.adapters.deck.parse`,
which refuses keywords it does not know and so most real decks. The schedule is read with the lenient walker of
:mod:`runsim.adapters.history`; region arrays with a line scanner of the sections before ``SCHEDULE`` that tokenises only the keywords it reads
(``DIMENS``, the ``*NUM`` arrays, ``EQUALS``/``COPY`` and ``INCLUDE``), so a grid of millions of numbers is never tokenised. INCLUDE files are
followed, each one asked of ``can_read`` when it is given.

**Editing** (:func:`apply_rates`, :func:`apply_multipliers`) takes the text of the main deck file and returns ``(text, notes)``: the edited text
and a sentence for each thing a reader should know. Neither touches a file nor changes its arguments, and neither needs the deck to be one
``parse()`` accepts. INCLUDEd files are not edited (see :func:`apply_rates` for what that means for the schedule, and
:func:`inline_schedule_includes` for a deck whose dates live in an included file).

Conventions: periods are slices of ``[START, last report date]`` in whole days; a rate is keyed by ``(injector name, period index)``.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import math
import numbers
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np

from runsim.adapters import history
from runsim.adapters.deck import MONTHS, DeckError, _fields, _numbers, _Tok, _tokenize

__all__ = [
    "DeckInfo",
    "Injector",
    "MultiplierEdit",
    "Period",
    "RegionArrays",
    "apply_multipliers",
    "apply_rates",
    "deck_info",
    "injectors",
    "inline_schedule_includes",
    "periods",
    "read_region_arrays",
    "regions",
]

CanRead = Callable[[Path], bool] | None

_EPS = 1e-6
_MONTH_NAMES = [
    m for m, _ in sorted(((m, i) for m, i in MONTHS.items() if m != "JLY"), key=lambda mi: mi[1])
]
_FLUIDS = {"WATER": "WATER", "WAT": "WATER", "GAS": "GAS"}
_PROPS = ("PORO", "PERMX", "PERMY", "PERMZ")
#: the region arrays OPM Flow's MULTIREG/ADDREG take, by the letter of their item 4 (checked against OPM Flow 2026.04: 'FIPNUM' is refused)
REGION_LETTERS = {"MULTNUM": "M", "FLUXNUM": "F", "OPERNUM": "O"}
_SECTIONS = ("RUNSPEC", "GRID", "EDIT", "PROPS", "REGIONS", "SOLUTION", "SUMMARY", "SCHEDULE")
_SECTION_LINE = re.compile(
    r"^[ \t]*(" + "|".join(_SECTIONS) + r")[ \t]*(--[^\r\n]*)?\r?$", re.IGNORECASE | re.MULTILINE
)  # \r\n decks too
_REGION_NAME = re.compile(r"^[A-Z][A-Z0-9_]*NUM$")
_NOT_REGIONS = {"ACTNUM"}


@dataclass
class Injector:
    name: str
    fluid: Literal["WATER", "GAS"]
    rate: float | None  # the deck's surface rate at the start, when it is rate-controlled
    controlled_by: Literal["rate", "bhp", "other"]


@dataclass
class Period:
    index: int
    start_date: str  # YYYY-MM-DD
    end_date: str
    start_day: float  # days from START
    end_day: float


@dataclass
class MultiplierEdit:
    prop: Literal["PORO", "PERMX", "PERMY", "PERMZ"]
    region_keyword: str | None  # FIPNUM, MULTNUM, ... with region_id; or None
    region_id: int | None
    k_range: tuple[int, int] | None  # layers K1..K2, 1-based and inclusive; or None
    mode: Literal["multiply", "add"]  # add: porosity only
    value: float


@dataclass
class RegionArrays:
    dims: tuple[int, int, int] | None  # DIMENS
    arrays: dict[str, np.ndarray] = field(
        default_factory=dict
    )  # region keyword -> ids, natural order (i fastest)


# ── reading ───────────────────────────────────────────────────────────────────


def _matches(pattern: str, wells: Sequence[str]) -> list[str]:
    if "*" in pattern or "?" in pattern:
        return [w for w in wells if fnmatch.fnmatchcase(w, pattern)]
    return [pattern]


def _float(tok: _Tok | None) -> float | None:
    if tok is None:
        return None
    try:
        return float(tok.text)
    except ValueError:
        return None


def _control(mode: str | None) -> Literal["rate", "bhp", "other"]:
    return "rate" if mode == "RATE" else "bhp" if mode == "BHP" else "other"


def injectors(path: str | Path, *, can_read: CanRead = None) -> list[Injector]:
    """The water and gas injectors of the deck (wells with a ``WCONINJE`` or ``WCONINJH`` record), in the order ``WELSPECS`` names them, each
    as its first record sets it: its fluid, how it is controlled and, when that is by rate, the rate. Oil injectors are left out."""
    return _injectors(history.walk(path, can_read=can_read))


def _injectors(items: list[history.Item]) -> list[Injector]:
    wells: list[str] = []
    found: dict[str, Injector] = {}
    passed: set[str] = set()
    for kw, recs in items:
        if kw == "WELSPECS":
            for rec in recs:
                f = _fields(rec, 1)
                if f[0] is not None and f[0].text not in wells:
                    wells.append(f[0].text)
        elif kw in ("WCONINJE", "WCONINJH"):
            for rec in recs:
                f = _fields(rec, 12)
                if f[0] is None:
                    continue
                fluid = _FLUIDS.get(f[1].text.upper()) if f[1] is not None else None
                if kw == "WCONINJE":
                    mode, rate = (f[3].text.upper() if f[3] is not None else None), _float(f[4])
                else:  # the history keyword: rate control unless item 12 says otherwise
                    mode, rate = (
                        (f[11].text.upper() if f[11] is not None else "RATE"),
                        _float(f[3]),
                    )
                for well in _matches(f[0].text, wells):
                    if well in found or well in passed:
                        continue
                    if fluid is None:
                        passed.add(well)
                        continue
                    how = _control(mode)
                    found[well] = Injector(well, fluid, rate if how == "rate" else None, how)  # type: ignore[arg-type]
    order = {w: i for i, w in enumerate(wells)}
    return sorted(found.values(), key=lambda inj: order.get(inj.name, len(order)))


def _report_days(items: list[history.Item]) -> tuple[datetime, list[float]]:
    """START and the report times (days from START) of the schedule."""
    start = history.start_of(items)
    now, out = 0.0, []
    for kw, recs in items:
        if kw == "DATES":
            for rec in recs:
                now = (history.read_date(rec, "DATES") - start).total_seconds() / 86400.0
                out.append(now)
        elif kw == "TSTEP" and recs:
            for v in _numbers(recs[0], "TSTEP"):
                if v is None:
                    raise DeckError("TSTEP: a step cannot be defaulted")
                now += float(v)
                out.append(now)
    return start, out


def periods(
    path: str | Path, n: int, ends: list[str] | None = None, *, can_read: CanRead = None
) -> list[Period]:
    """The schedule from START to its last report date cut into ``n`` periods of equal length in whole days (a ``TSTEP`` schedule is counted
    in days from START like any other). ``ends`` (ISO dates, one per period, increasing, the last no later than the last report date) sets
    where each period ends instead. ``ValueError`` for periods that cannot be made; ``DeckError`` for a deck whose schedule advances no time."""
    return _periods(history.walk(path, can_read=can_read), n, ends)


def _periods(items: list[history.Item], n: int, ends: list[str] | None) -> list[Period]:
    if n < 1:
        raise ValueError("give at least one period")
    start, days = _report_days(items)
    if not days or days[-1] <= 0:
        raise DeckError("the schedule advances no time (no DATES or TSTEP after START)")
    total = days[-1]
    first = start.date()
    if ends is None:
        bounds = [0.0] + [float(math.floor(k * total / n + 0.5)) for k in range(1, n)] + [total]
    else:
        if len(ends) != n:
            raise ValueError(f"give one end date per period ({n}), not {len(ends)}")
        try:
            parsed = [date.fromisoformat(e) for e in ends]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"period ends must be dates as YYYY-MM-DD: {exc}") from exc
        bounds = [0.0] + [float((d - first).days) for d in parsed]
        if bounds[-1] > total + _EPS:
            raise ValueError(
                f"the last period ends after the schedule ({(start + timedelta(days=total)).date().isoformat()})"
            )
    if any(b <= a for a, b in zip(bounds, bounds[1:], strict=False)):
        raise ValueError(
            "each period must be at least a day long and start after the one before"
            if ends is not None
            else f"the schedule is too short for {n} periods of at least a day"
        )

    def iso(day: float) -> str:
        return (start + timedelta(days=day)).date().isoformat()

    return [
        Period(k, iso(a), iso(b), a, b)
        for k, (a, b) in enumerate(zip(bounds, bounds[1:], strict=False))
    ]


@dataclass
class DeckInfo:
    injectors: list[Injector]
    periods: list[Period]
    regions: dict[str, list[int]]
    producers: list[
        str
    ]  # wells with a WCONPROD or WCONHIST record, in the order the deck names them
    has_history: bool  # a WCONHIST or WCONINJH record
    start_date: str
    end_date: str  # the last report date


def deck_info(path: str | Path, n: int = 1, *, can_read: CanRead = None) -> DeckInfo:
    """What a deck offers an optimisation, read once: :func:`injectors`, :func:`periods` (``n`` of them), :func:`regions`, the producers,
    whether it carries a history, and the dates its schedule runs between."""
    items = history.walk(path, can_read=can_read)
    start, days = _report_days(items)
    wells: list[str] = []
    producers: list[str] = []
    for kw, recs in items:
        if kw == "WELSPECS":
            wells += [
                f[0].text
                for f in (_fields(rec, 1) for rec in recs)
                if f[0] is not None and f[0].text not in wells
            ]
        elif kw in ("WCONPROD", "WCONHIST"):
            for rec in recs:
                f = _fields(rec, 1)
                if f[0] is not None:
                    producers += [w for w in _matches(f[0].text, wells) if w not in producers]
    order = {w: i for i, w in enumerate(wells)}
    return DeckInfo(
        injectors=_injectors(items),
        periods=_periods(items, n, None),
        regions=regions(path, can_read=can_read),
        producers=sorted(producers, key=lambda w: order.get(w, len(order))),
        has_history=any(kw in ("WCONHIST", "WCONINJH") for kw, _ in items),
        start_date=start.date().isoformat(),
        end_date=(start + timedelta(days=days[-1] if days else 0.0)).date().isoformat(),
    )


class _RegionReader:
    """DIMENS and the ``*NUM`` arrays of the sections before SCHEDULE, INCLUDE files followed."""

    def __init__(self, can_read: CanRead) -> None:
        self.can_read = can_read
        self.section: str | None = None
        self.done = False
        self.out = RegionArrays(None)

    def file(self, path: Path, seen: tuple[Path, ...]) -> None:
        path = path.resolve()
        if path in seen:
            raise DeckError(f"INCLUDE loop at {path.name}")
        try:
            text = path.read_text(errors="replace")
        except OSError as exc:
            raise DeckError(f"cannot read {path}: {exc.strerror}") from exc
        lines = text.splitlines()
        i = 0
        while i < len(lines) and not self.done:
            stripped = lines[i].lstrip()
            if not stripped or not stripped[0].isalpha():
                i += 1
                continue
            word = re.match(r"\w+", stripped).group().upper()  # type: ignore[union-attr]
            if word == "TITLE":
                i += 2
            elif word in _SECTIONS:
                self.section = word
                self.done = word == "SCHEDULE"
                i += 1
            elif word == "INCLUDE":
                recs, i = _records(lines, i, 1)
                if recs and recs[0]:
                    target = path.parent / recs[0][0].text
                    if (self.can_read is None or self.can_read(target)) and target.is_file():
                        self.file(target, (*seen, path))
            elif word == "DIMENS":
                recs, i = _records(lines, i, 1)
                try:
                    v = _numbers(recs[0], "DIMENS") if recs else []
                    if len(v) >= 3 and all(x is not None for x in v[:3]):
                        self.out.dims = (int(v[0]), int(v[1]), int(v[2]))  # type: ignore[arg-type]
                except DeckError:
                    pass
            elif word in ("EQUALS", "COPY", "ADD", "MULTIPLY", "MINVALUE", "MAXVALUE"):
                recs, i = _records(lines, i, None)
                if word in ("EQUALS", "COPY"):
                    for rec in recs:
                        self.operate(word, rec)
            elif (
                _REGION_NAME.match(word)
                and word not in _NOT_REGIONS
                and self.section in ("GRID", "REGIONS")
            ):
                recs, i = _records(lines, i, 1)
                try:
                    values = _numbers(recs[0], word) if recs else []
                except DeckError:  # not an array (a mnemonic in a report keyword)
                    continue
                if values:
                    self.out.arrays[word] = np.asarray(
                        [0 if v is None else int(v) for v in values], dtype=np.int64
                    )
            else:
                i += 1

    def operate(self, op: str, rec: list[_Tok]) -> None:
        f = _fields(rec, 8)
        if f[0] is None or f[1] is None or self.out.dims is None:
            return
        target = (f[1] if op == "COPY" else f[0]).text.upper()
        if not _REGION_NAME.match(target) or target in _NOT_REGIONS:
            return
        nx, ny, nz = self.out.dims
        try:
            box = [
                int(t.text) if t is not None else d
                for t, d in zip(f[2:8], (1, nx, 1, ny, 1, nz), strict=True)
            ]
            value = None if op == "COPY" else int(float(f[1].text))
        except ValueError:
            return
        arr = self.out.arrays.get(target)
        if arr is None or arr.size != nx * ny * nz:
            arr = np.ones(nx * ny * nz, dtype=np.int64)
        grid = arr.reshape(nz, ny, nx).copy()
        sl = (slice(box[4] - 1, box[5]), slice(box[2] - 1, box[3]), slice(box[0] - 1, box[1]))
        if op == "COPY":
            src = self.out.arrays.get(f[0].text.upper())
            if src is None or src.size != grid.size:
                return
            grid[sl] = src.reshape(nz, ny, nx)[sl]
        else:
            grid[sl] = value
        self.out.arrays[target] = grid.ravel()


def _records(lines: list[str], index: int, count: int | None) -> tuple[list[list[_Tok]], int]:
    """The records after the keyword on ``lines[index]``: ``count`` of them, or (None) up to an empty one. Returns them and the index of the
    first line after the last slash read. Lines are tokenised one at a time, so nothing past the records is."""
    recs: list[list[_Tok]] = []
    buf: list[_Tok] = []
    i = index
    first = True
    while i < len(lines):
        toks = _tokenize(lines[i])
        if first:
            toks, first = toks[1:], False  # the keyword
        i += 1
        for tok in toks:
            if not tok.is_slash:
                buf.append(tok)
                continue
            if count is None and not buf:
                return recs, i
            recs.append(buf)
            buf = []
            if count is not None and len(recs) >= count:
                return recs, i
    return recs, i


def read_region_arrays(path: str | Path, *, can_read: CanRead = None) -> RegionArrays:
    """DIMENS and the region arrays (``FIPNUM``, ``SATNUM``, ``MULTNUM``, ... any ``*NUM`` but ``ACTNUM``) given in GRID or REGIONS, as
    written or set by ``EQUALS``/``COPY`` (a ``BOX`` keyword is not followed)."""
    reader = _RegionReader(can_read)
    reader.file(Path(path), ())
    return reader.out


def regions(path: str | Path, *, can_read: CanRead = None) -> dict[str, list[int]]:
    """Each region keyword of the deck and the region ids it uses (ids above zero), sorted."""
    arrays = read_region_arrays(path, can_read=can_read).arrays
    return {k: sorted(int(v) for v in np.unique(a) if v > 0) for k, a in sorted(arrays.items())}


# ── text helpers ──────────────────────────────────────────────────────────────


def _num(v: float) -> str:
    return f"{v:.10g}"


def _line_start(text: str, pos: int) -> int:
    return text.rfind("\n", 0, pos) + 1


def _line_after(text: str, pos: int) -> int:
    nl = text.find("\n", pos)
    return len(text) if nl < 0 else nl + 1


def _first_on_line(toks: list[_Tok], i: int) -> bool:
    return i == 0 or toks[i - 1].line != toks[i].line


def _last_on_line(toks: list[_Tok], i: int) -> bool:
    return i >= len(toks) - 1 or toks[i + 1].line != toks[i].line


def _span(text: str, toks: list[_Tok], a: int, b: int) -> tuple[int, int]:
    """The text of tokens ``a..b``: whole lines when nothing else shares them."""
    s, e = toks[a].pos, toks[b].end
    if _first_on_line(toks, a) and _last_on_line(toks, b):
        return _line_start(text, s), _line_after(text, e)
    return s, e


def _after(text: str, toks: list[_Tok], b: int) -> tuple[int, str]:
    """Where to insert lines after token ``b``, and what to put first so they start on a line of their own."""
    if _last_on_line(toks, b):
        e = _line_after(text, toks[b].end)
        return e, "" if e == 0 or text[e - 1] == "\n" else "\n"
    return toks[b].end, "\n"


def _before(text: str, toks: list[_Tok], a: int) -> tuple[int, str]:
    if _first_on_line(toks, a):
        return _line_start(text, toks[a].pos), ""
    return toks[a].pos, "\n"


def _splice(
    text: str, ops: list[tuple[int, int, str]], first: frozenset[int] = frozenset()
) -> str:
    """Apply (start, end, replacement) edits that do not overlap; edits at one place keep their order, except that the edits whose index
    is in ``first`` come before the others there."""
    out, cursor = [], 0
    order = sorted(
        range(len(ops)), key=lambda n: (ops[n][0], n not in first)
    )  # sorted() is stable
    for s, e, rep in (ops[n] for n in order):
        if s < cursor:
            raise AssertionError("overlapping deck edits")
        out.append(text[cursor:s])
        out.append(rep)
        cursor = e
    out.append(text[cursor:])
    return "".join(out)


def _newline(text: str) -> str:
    """The deck's line ending, which inserted text uses too."""
    return "\r\n" if "\r\n" in text else "\n"


def _ending(ops: list[tuple[int, int, str]], nl: str) -> list[tuple[int, int, str]]:
    return ops if nl == "\n" else [(s, e, rep.replace("\n", nl)) for s, e, rep in ops]


def _schedule_body(text: str) -> int | None:
    """Where the schedule's keywords begin: the line after the ``SCHEDULE`` section line (None without one)."""
    m = next((m for m in _SECTION_LINE.finditer(text) if m.group(1).upper() == "SCHEDULE"), None)
    return None if m is None else _line_after(text, m.end())


# ── rates ─────────────────────────────────────────────────────────────────────


@dataclass
class _Advance:
    kw: history.Keyword
    index: int  # record (DATES) or value (TSTEP) of the keyword
    before: float
    after: float


@dataclass
class _Record:
    pos: int  # where in the schedule text
    fluid: str | None
    bhp: str  # the BHP limit as written, or 1*
    status: str = "OPEN"  # OPEN, or SHUT/STOP while the deck keeps the well shut


def _check_rates(periods: Sequence[Period], rates: Mapping[tuple[str, int], float]) -> list[str]:
    if not periods:
        raise ValueError("give at least one period")
    if [p.index for p in periods] != list(range(len(periods))):
        raise ValueError("periods must be numbered 0, 1, ... in order")
    if any(b.start_day <= a.start_day for a, b in zip(periods, periods[1:], strict=False)):
        raise ValueError("periods must start one after the other")
    names: list[str] = []
    for (name, k), rate in rates.items():
        if not 0 <= k < len(periods):
            raise ValueError(f"{name}: there is no period {k}")
        if (
            not isinstance(rate, numbers.Real)
            or isinstance(rate, bool)
            or not math.isfinite(rate)
            or rate < 0
        ):
            raise ValueError(
                f"{name}, period {k}: the rate must be a number of at least zero, not {rate!r}"
            )
        if name not in names:
            names.append(name)
    for name in names:
        missing = [k for k in range(len(periods)) if (name, k) not in rates]
        if missing:
            raise ValueError(f"{name}: no rate for period {', '.join(str(k) for k in missing)}")
    return names


def _date_record(day: date) -> str:
    return f" {day.day} {_MONTH_NAMES[day.month - 1]} {day.year} /\n"


def apply_rates(
    text: str, periods: Sequence[Period], rates: Mapping[tuple[str, int], float]
) -> tuple[str, list[str]]:
    """The deck text with each optimised injector (a name in ``rates``) put on ``RATE`` control at the start of every period, at the given
    rate, and a note for each change a reader should know about.

    * A ``DATES`` record is added at each period start that is not a report date. A ``TSTEP`` that a period start falls inside is split: the
      steps before it, the new date, and the rest of the step, so every later report time stays where it was. A period start on a step's end
      splits the ``TSTEP`` with no new date.
    * At each period start a ``WCONINJE`` lists every optimised injector with its fluid and BHP limit as the deck last gave them, status
      ``OPEN``, control ``RATE`` and the period's rate. It goes after the deck's own keywords at that date, so it wins over them. An injector
      the schedule names (``WELSPECS``) only later gets its record there instead.
    * The optimisation of an injector starts at its first injecting record in the deck (a ``WCONINJE``/``WCONINJH`` for it whose status is
      not ``SHUT`` or ``STOP``): the deck's records before it are kept, and a period that starts before it gets its record there instead.
      An injector the deck never opens for injection starts with the first period (or where ``WELSPECS`` names it), its fluid taken from
      ``WELSPECS``. A note gives each injector's start and its date.
    * From its start on, the deck's own ``WCONINJE`` and ``WCONINJH`` records for an optimised injector are removed (a keyword left empty goes
      too). A record that names it through a wildcard (``'I*'``) or a well list (``'*INJ'``, resolved from ``WLIST``) is kept, as it may set
      other wells, and the rates are written again after it; so they are after a ``WELTARG`` or ``WELOPEN`` that names it. A list that cannot
      be resolved is taken to name every optimised injector. Each of these is noted with its keyword, well and date.
    * The deck's shut-ins and BHP limits hold; the optimised rate replaces only the rate target. A ``WELTARG <well> BHP <v>`` becomes the BHP
      limit of the records written from there on; a ``WELOPEN <well> SHUT`` (or ``STOP``), or a removed record of the deck's own that shuts
      it, keeps the records written from there on at that status until the deck opens the well again (``WELOPEN ... OPEN`` or an injecting
      record), and a record is written again right after each such change. A ``WELOPEN ... OPEN`` of an injector the deck set up shut is
      its start. A ``WELOPEN`` that names connections (I, J, K, ...) does not change the well's status.
    * **Real decks must go through** :func:`inline_schedule_includes` **first.** The text cannot see inside an ``INCLUDE``, which may hold
      ``DATES`` or ``TSTEP``; so a period's record that would go at or after an ``INCLUDE`` in the schedule is refused (``DeckError``) rather
      than placed at a wrong date. An ``INCLUDE`` after every period's place is allowed, and the rates are written again after it.

    Inserted lines use the deck's own line ending (``\\r\\n`` or ``\\n``).

    ``ValueError`` for rates that do not give every optimised injector a rate in every period; ``DeckError`` for a text with no SCHEDULE, an
    optimised injector whose fluid the text does not give, or a schedule INCLUDE in the way."""
    names = _check_rates(periods, rates)
    base = _schedule_body(text)
    if base is None:
        raise DeckError("the deck has no SCHEDULE section")
    body = text[base:]
    toks = _tokenize(body)
    start = datetime.fromisoformat(periods[0].start_date) - timedelta(days=periods[0].start_day)
    starts = [p.start_day for p in periods]

    def period_at(t: float) -> int:
        return (
            max(k for k, s in enumerate(starts) if s <= t + _EPS) if t + _EPS >= starts[0] else 0
        )

    advances: list[_Advance] = []
    defined: dict[
        str, tuple[int, int, float]
    ] = {}  # name -> (block, position, time) of the WELSPECS that names it first
    begins: dict[
        str, tuple[int, int, float, str]
    ] = {}  # name -> (block, position, time, keyword) of its first injecting record
    phases: dict[str, str] = {}  # name -> the preferred phase WELSPECS gives
    wlists: dict[str, list[str] | None] = {}  # well list -> its wells (None: not resolved)
    includes: list[tuple[int, str]] = []  # (position, file) of each INCLUDE in the schedule
    records: dict[str, list[_Record]] = {n: [] for n in names}
    modes: dict[str, set[str]] = {n: set() for n in names}
    ops: list[tuple[int, int, str]] = []
    restates: list[tuple[int, str, float, list[str]]] = []  # (position, lead, time, injectors)
    notes: list[str] = []
    end = len(body)
    now = 0.0

    def day_of(t: float) -> str:
        return (start + timedelta(days=t)).date().isoformat()

    def targets(pattern: str) -> tuple[list[str], bool]:
        """The optimised injectors a record's well name may set, and whether that is known (an unresolved well list may set any)."""
        if pattern.startswith("*") and len(pattern) > 1:  # a well list, never a pattern
            wells = wlists.get(pattern)
            return (
                (list(names), False) if wells is None else ([n for n in names if n in wells], True)
            )
        if "*" in pattern or "?" in pattern:
            return [n for n in names if fnmatch.fnmatchcase(n, pattern)], True
        return ([pattern] if pattern in records else []), True

    def touched_note(keyword: str, pattern: str, who: list[str], resolved: bool) -> str:
        unknown = (
            ""
            if resolved
            else f" (the well list '{pattern}' is not resolved from WLIST here, so it is taken to set every optimised injector)"
        )
        return (
            f"{keyword} '{pattern}' on {day_of(now)} sets {', '.join(who)}{unknown}; it is kept and the optimised rate is written again "
            "after it."
        )

    def fold(n: str, pos: int, bhp: str | None = None, status: str | None = None) -> None:
        """The deck changes an injector's BHP limit or opens or shuts it at ``pos``: the records written from there on carry that."""
        if records[n]:
            last = records[n][-1]
            records[n].append(
                _Record(
                    pos,
                    last.fluid,
                    last.bhp if bhp is None else bhp,
                    last.status if status is None else status,
                )
            )

    def status_note(keyword: str, pattern: str, who: list[str], status: str) -> str:
        if status in ("SHUT", "STOP"):
            return (
                f"{keyword} '{pattern}' {status} on {day_of(now)}: {', '.join(who)} stays shut until the deck opens it; the optimised rate "
                "applies once it is open (the optimised records are written with status "
                + status
                + " until then)."
            )
        return f"{keyword} '{pattern}' OPEN on {day_of(now)}: the deck opens {', '.join(who)} again; the optimised rate applies from there."

    for kw in history.keywords(toks):
        name = kw.name
        if name == "END":
            end = _before(body, toks, kw.at)[0]
            break
        if name == "DATES":
            for r, rec in enumerate(kw.records):
                after = (history.read_date(rec, "DATES") - start).total_seconds() / 86400.0
                advances.append(_Advance(kw, r, now, after))
                now = after
        elif name == "TSTEP":
            for v, (_, step) in enumerate(_steps(kw)):
                advances.append(_Advance(kw, v, now, now + step))
                now += step
        elif name == "WELSPECS":
            for rec in kw.records:
                f = _fields(rec, 6)
                if f[0] is not None and f[0].text in records and f[0].text not in defined:
                    defined[f[0].text] = (len(advances), f[0].pos, now)
                    if f[5] is not None and f[5].text.upper() in _FLUIDS:
                        phases[f[0].text] = _FLUIDS[f[5].text.upper()]
        elif name == "WLIST":
            for rec in kw.records:
                f = _fields(rec, 2)
                if f[0] is None or f[1] is None:
                    continue
                listed, action, wells = f[0].text, f[1].text.upper(), [t.text for t in rec[2:]]
                now_in = wlists.get(listed, [])
                if action == "NEW":
                    wlists[listed] = wells
                elif action in ("ADD", "MOV") and now_in is not None:
                    wlists[listed] = now_in + [w for w in wells if w not in now_in]
                elif action == "DEL" and now_in is not None:
                    wlists[listed] = [w for w in now_in if w not in wells]
                else:
                    wlists[listed] = None
        elif name in ("WELTARG", "WELOPEN"):
            # The deck's shut-ins and BHP targets hold; the optimised rate only replaces the rate target. So a WELTARG BHP becomes the BHP
            # limit of the records written from there on, and a WELOPEN SHUT/STOP their status until a WELOPEN OPEN (or an injecting record).
            wild = []
            for rec in kw.records:
                f = _fields(rec, 7)
                if f[0] is None:
                    continue
                hit, resolved = targets(f[0].text)
                pos = rec[0].pos
                change: tuple[str, str] | None = None
                if (
                    resolved
                    and name == "WELTARG"
                    and f[1] is not None
                    and f[1].text.upper() == "BHP"
                    and f[2] is not None
                ):
                    change = ("bhp", f[2].text)
                elif (
                    resolved and name == "WELOPEN" and all(t is None for t in f[2:7])
                ):  # the well, not some of its connections
                    status = (
                        "OPEN"
                        if f[1] is None or f[1].text.upper() in ("OPEN", "AUTO")
                        else f[1].text.upper()
                    )
                    change = ("status", status)
                if change is not None:
                    for n in hit:
                        fold(n, pos, **{change[0]: change[1]})
                        if change == ("status", "OPEN") and n not in begins and records[n]:
                            begins[n] = (
                                len(advances),
                                pos,
                                now,
                                "WELOPEN",
                            )  # the deck set it up shut and opens it here
                who = [
                    n for n in hit if n in begins
                ]  # before its start, the deck's own controls hold
                if who:
                    wild += [n for n in who if n not in wild]
                    if change is None:
                        notes.append(touched_note(name, f[0].text, who, resolved))
                    elif change[0] == "bhp":
                        notes.append(
                            f"WELTARG '{f[0].text}' BHP {change[1]} on {day_of(now)}: the BHP limit of {', '.join(who)} is now "
                            f"{change[1]}, and the optimised records keep it."
                        )
                    else:
                        notes.append(status_note(name, f[0].text, who, change[1]))
            if wild:
                pos, lead = _after(body, toks, kw.end - 1)
                restates.append((pos, lead, now, wild))
        elif name in ("WCONINJE", "WCONINJH"):
            kept, wild = False, []
            removed: list[tuple[int, int]] = []
            for rec, (a, b) in zip(kw.records, kw.spans, strict=False):
                f = _fields(rec, 12)
                if f[0] is None:
                    kept = True
                    continue
                pattern = f[0].text
                fluid = (
                    _FLUIDS.get(f[1].text.upper(), f[1].text.upper()) if f[1] is not None else None
                )
                if name == "WCONINJE":
                    mode = f[3].text.upper() if f[3] is not None else "?"
                    bhp = f[6].text if f[6] is not None else "1*"
                else:
                    mode, bhp = (
                        "WCONINJH",
                        "1*",
                    )  # its BHP item is the measured pressure, not a limit
                injecting = f[2] is None or f[2].text.upper() not in ("SHUT", "STOP")
                status = "OPEN" if injecting else f[2].text.upper()
                hit, resolved = targets(pattern)
                if resolved:
                    for n in hit:
                        was = records[n][-1] if records[n] else None
                        records[n].append(_Record(toks[a].pos, fluid, bhp, status))
                        if n not in begins and injecting:
                            begins[n] = (len(advances), toks[a].pos, now, name)
                        elif (
                            n in begins
                            and n == pattern
                            and was is not None
                            and (was.status, was.bhp) != (status, bhp)
                        ):
                            if n not in wild:
                                wild.append(
                                    n
                                )  # removed below, so its shut-in or limit is written again after it
                            if status != was.status:
                                notes.append(status_note(name, pattern, [n], status))
                if pattern in records:  # the injector by its own name
                    if pattern in begins:
                        modes[pattern].add(mode)
                        removed.append((a, b))
                    else:
                        kept = True  # before its start: left as it is
                    continue
                kept = True
                who = [n for n in hit if n in begins]
                if who:
                    if resolved:
                        for n in who:
                            modes[n].add(mode)
                    wild += [n for n in who if n not in wild]
                    notes.append(touched_note(name, pattern, who, resolved))
            if not kept and removed:
                s, e = _span(body, toks, kw.at, kw.end - 1)
                ops.append((s, e, ""))
            else:
                for a, b in removed:
                    s, e = _span(body, toks, a, min(b, len(toks) - 1))
                    ops.append((s, e, ""))
            if wild:
                pos, lead = _after(body, toks, kw.end - 1)
                restates.append((pos, lead, now, wild))
        elif name == "INCLUDE":
            target = kw.records[0][0].text if kw.records and kw.records[0] else "?"
            includes.append((toks[kw.at].pos, target))
            pos, lead = _after(body, toks, kw.end - 1)
            restates.append((pos, lead, now, list(names)))
            notes.append(
                f"INCLUDE '{target}' in SCHEDULE is not edited; the optimised rates are written again after it, so records in it for "
                "these injectors do not hold. If it holds DATES or TSTEP, inline it first (inline_schedule_includes)."
            )

    for n in names:
        if n in begins:
            block, _, t, how = begins[n]
            notes.append(
                f"{n}: the optimised rates apply from {day_of(t)}, its first injecting record ({how}); the deck's records before "
                "that are kept."
            )
            continue
        if not records[n] and n not in phases:
            hint = (
                "; its records may be in an INCLUDE file: run inline_schedule_includes on the deck first"
                if includes
                else ""
            )
            raise DeckError(
                f"the deck has no WCONINJE or WCONINJH record for {n} in its main file, so its fluid is not known{hint}"
            )
        if not records[n]:
            records[n].append(_Record(-1, phases[n], "1*"))
        # the deck never opens it: the optimisation opens it from its start, so its shut records do not hold
        records[n] = [dataclasses.replace(r, status="OPEN") for r in records[n]]
        block, pos, t = defined.get(n, (0, -1, 0.0))
        begins[n] = (block, pos, t, "")
        notes.append(
            f"{n}: the deck has no WCONINJE or WCONINJH that opens it for injection, so the optimised rates apply from {day_of(t)}"
            f"{' (where WELSPECS names it)' if n in defined and t > 0 else ', the start of the first period'}."
        )

    times = [0.0] + [adv.after for adv in advances]
    # (advance index, time, new date?) -> injectors; an advance index past the last advance is the end of the schedule
    groups: dict[tuple[int, float, bool], list[tuple[str, int]]] = {}

    def place(t: float) -> tuple[int, float, bool]:
        same = [j for j, tj in enumerate(times) if abs(tj - t) < _EPS]
        if same:
            return same[-1], times[same[-1]], False
        j = max((j for j, tj in enumerate(times) if tj < t), default=0)
        return j, t, True

    for k, p in enumerate(periods):
        for n in names:
            block = begins[n][0]  # from its first injecting record on
            if p.start_day + _EPS >= times[block]:
                key = place(p.start_day)
                if key[0] < block:  # same time as the WELSPECS, but an earlier block
                    key = (block, times[block], False)
            else:  # the period starts before the injector exists: its record goes where it is named
                nxt = starts[k + 1] if k + 1 < len(starts) else math.inf
                if times[block] >= nxt - _EPS:
                    continue
                key = (block, times[block], False)
            groups.setdefault(key, []).append((n, k))

    def record_line(n: str, k: int, pos: int) -> str:
        before = [r for r in records[n] if r.pos < pos]
        r = before[-1] if before else records[n][0]
        if r.fluid not in ("WATER", "GAS"):
            raise DeckError(
                f"{n} injects {r.fluid or 'an unknown fluid'}; only water and gas injectors can be optimised"
            )
        return (
            f" '{n}' '{r.fluid}' '{r.status}' 'RATE' {_num(float(rates[(n, k)]))} 1* {r.bhp} /\n"
        )

    def wconinje(entries: list[tuple[str, int]], pos: int) -> str:
        return "WCONINJE\n" + "".join(record_line(n, k, pos) for n, k in entries) + "/\n"

    def payloads(j: int, pos: int) -> tuple[str, float | None]:
        """The text to insert before advance ``j`` and the last new date in it (days), if any."""
        out, last = [], None
        for (jj, t, new), entries in sorted(
            ((key, e) for key, e in groups.items() if key[0] == j),
            key=lambda ke: (ke[0][2], ke[0][1]),
        ):
            if new:
                day = (start + timedelta(days=t)).date()
                out.append("DATES\n" + _date_record(day) + "/\n")
                notes.append(
                    f"Added DATES {day.isoformat()}: period {entries[0][1] + 1} starts there."
                )
                last = t
            out.append(wconinje(entries, pos))
        return "".join(out), last

    def position(j: int) -> int:
        """Where the records placed before advance ``j`` go (roughly: at that advance)."""
        if j >= len(advances):
            return end
        adv = advances[j]
        return toks[adv.kw.spans[adv.index][0] if adv.kw.name == "DATES" else adv.kw.at].pos

    if includes:
        first_include, included = min(includes)
        late = sorted({key[1] for key in groups if position(key[0]) > first_include})
        if late:
            raise DeckError(
                f"a period's rates would go after INCLUDE '{included}' in SCHEDULE (on {day_of(late[0])}), but this text cannot see "
                "whether that file advances time; run inline_schedule_includes on the deck first"
            )

    by_keyword: dict[int, list[int]] = {}
    for j, adv in enumerate(advances):
        by_keyword.setdefault(adv.kw.at, []).append(j)
    for at, js in by_keyword.items():
        kw = advances[js[0]].kw
        if kw.name == "DATES":
            for j in js:
                adv = advances[j]
                if not any(key[0] == j for key in groups):
                    continue
                if adv.index == 0:
                    pos, lead = _before(body, toks, kw.at)
                    text_in, _ = payloads(j, toks[kw.at].pos)
                    ops.append((pos, pos, lead + text_in))
                else:
                    pos, lead = _after(body, toks, kw.spans[adv.index - 1][1])
                    text_in, _ = payloads(j, toks[kw.spans[adv.index][0]].pos)
                    ops.append((pos, pos, lead + "/\n" + text_in + "DATES\n"))
        else:
            if not any(key[0] in js for key in groups):
                continue
            pieces, acc = [], []
            for j, (written, _) in zip(js, _steps(kw), strict=True):
                adv = advances[j]
                text_in, last = payloads(j, toks[kw.at].pos)
                if text_in:
                    if acc:
                        pieces.append(f"TSTEP\n {_compress(acc)} /\n")
                        acc = []
                    pieces.append(text_in)
                acc.append(written if last is None else _num(adv.after - last))
            pieces.append(f"TSTEP\n {_compress(acc)} /")
            s = _before(body, toks, kw.at)[0]
            e = toks[min(kw.spans[0][1], len(toks) - 1)].end
            ops.append((s, e, "".join(pieces)))

    tail = len(advances)
    if any(key[0] == tail for key in groups):
        lead = "" if end == 0 or body[end - 1] == "\n" else "\n"
        text_in, _ = payloads(tail, end)
        ops.append((end, end, lead + text_in))

    early: set[int] = set()
    for pos, lead, t, who in restates:
        k = period_at(t)
        ready = [n for n in who if begins[n][1] < pos]
        if ready:  # before a period's insertion at the same place: the period's rate wins
            early.add(len(ops))
            ops.append((pos, pos, lead + wconinje([(n, k) for n in ready], pos)))

    for n in names:
        changed = sorted(modes[n] - {"RATE"})
        if "WCONINJH" in changed:
            notes.append(
                f"{n} had history control (WCONINJH) in the deck; it is now on RATE control with the optimised rates."
            )
            changed.remove("WCONINJH")
        if changed:
            notes.append(
                f"{n} was controlled by {', '.join(changed)} in the deck; it is now on RATE control with the optimised rates."
            )
    notes.append(f"Set the injection rates of {', '.join(names)} in {len(periods)} period(s).")
    return text[:base] + _splice(body, _ending(ops, _newline(text)), frozenset(early)), notes


def _steps(kw: history.Keyword) -> list[tuple[str, float]]:
    """The steps of a TSTEP keyword: each as written (a repeat ``4*30`` gives four ``30``) and in days."""
    out: list[tuple[str, float]] = []
    for tok in kw.records[0] if kw.records else []:
        count, star, value = tok.text.partition("*")
        try:
            k = int(count) if star else 1
            days = float(value if star else tok.text)
        except ValueError as exc:
            raise DeckError(f"TSTEP: cannot read '{tok.text}' as a step") from exc
        out += [(value if star else tok.text, days)] * k
    return out


def _compress(values: list[str]) -> str:
    out: list[str] = []
    i = 0
    while i < len(values):
        j = i
        while j < len(values) and values[j] == values[i]:
            j += 1
        out.append(f"{j - i}*{values[i]}" if j - i > 1 else values[i])
        i = j
    return " ".join(out)


def inline_schedule_includes(
    path: str | Path, *, can_read: CanRead = None
) -> tuple[str, list[str]]:
    """The text of the deck at ``path`` with every ``INCLUDE`` in its schedule replaced by the included file's text (recursively), so that
    :func:`apply_rates` can see and place its dates. The files are only read; an INCLUDE that ``can_read`` refuses or that cannot be read is
    left as it is, with a note."""
    path = Path(path)
    text = path.read_text(errors="replace")
    base = _schedule_body(text)
    if base is None:
        return text, []
    notes: list[str] = []
    body = _inline(text[base:], path.parent, (path.resolve(),), can_read, notes, _newline(text))
    return text[:base] + body, notes


def _inline(
    body: str, folder: Path, seen: tuple[Path, ...], can_read: CanRead, notes: list[str], nl: str
) -> str:
    toks = _tokenize(body)
    ops: list[tuple[int, int, str]] = []
    for kw in history.keywords(toks):
        if kw.name == "END":
            break
        if kw.name != "INCLUDE" or not kw.records or not kw.records[0]:
            continue
        name = kw.records[0][0].text
        target = folder / name
        if can_read is not None and not can_read(target):
            notes.append(
                f"INCLUDE '{name}' in SCHEDULE could not be read here and is left as it is."
            )
            continue
        if target.resolve() in seen:
            raise DeckError(f"INCLUDE loop at {target.name}")
        try:
            inner = target.read_text(errors="replace")
        except OSError:
            notes.append(f"INCLUDE '{name}' in SCHEDULE could not be read and is left as it is.")
            continue
        inner = _inline(inner, target.parent, (*seen, target.resolve()), can_read, notes, nl)
        s, e = _span(body, toks, kw.at, min(kw.end - 1, len(toks) - 1))
        lead = "" if s == 0 or body[s - 1] == "\n" else "\n"
        ops.append(
            (
                s,
                e,
                f"{lead}-- copied from '{name}'{nl}{inner}{'' if inner.endswith(chr(10)) else nl}-- end of '{name}'{nl}",
            )
        )
        notes.append(
            f"INCLUDE '{name}' in SCHEDULE was copied into the deck so its dates can be edited; the file itself is not changed."
        )
    return _splice(body, ops)


# ── multipliers ───────────────────────────────────────────────────────────────


def _check_edit(e: MultiplierEdit) -> None:
    if e.prop not in _PROPS:
        raise ValueError(f"{e.prop}: only {', '.join(_PROPS)} can be edited")
    if e.mode not in ("multiply", "add"):
        raise ValueError(f"{e.mode}: the mode is multiply or add")
    if e.mode == "add" and e.prop != "PORO":
        raise ValueError(f"{e.prop}: only porosity takes the add mode")
    if not isinstance(e.value, int | float) or not math.isfinite(e.value):
        raise ValueError(f"{e.prop}: the value must be a finite number")
    if (e.region_keyword is None) != (e.region_id is None):
        raise ValueError(f"{e.prop}: a region needs both its keyword and its number")
    if e.region_keyword is not None and e.k_range is not None:
        raise ValueError(f"{e.prop}: give a region or a range of layers, not both")
    if e.k_range is not None and not (1 <= e.k_range[0] <= e.k_range[1]):
        raise ValueError(f"{e.prop}: layers {e.k_range} are not a range K1 <= K2 from 1")


def _boxes(
    values: np.ndarray, dims: tuple[int, int, int], rid: int
) -> list[tuple[int, int, int, int, int, int]]:
    """The cells of region ``rid`` as boxes (1-based I1 I2 J1 J2 K1 K2): runs along I, merged over J and then over K where they line up."""
    nx, ny, nz = dims
    cells = values.reshape(nz, ny, nx) == rid
    out: list[list[int]] = []
    open_k: dict[tuple[int, int, int, int], int] = {}
    for k in range(nz):
        rects: list[list[int]] = []
        open_j: dict[tuple[int, int], int] = {}
        for j in range(ny):
            row = cells[k, j]
            nxt: dict[tuple[int, int], int] = {}
            i = 0
            while i < nx:
                if not row[i]:
                    i += 1
                    continue
                i0 = i
                while i < nx and row[i]:
                    i += 1
                run = (i0, i - 1)
                if run in open_j:
                    rects[open_j[run]][3] = j
                    nxt[run] = open_j[run]
                else:
                    rects.append([run[0], run[1], j, j])
                    nxt[run] = len(rects) - 1
            open_j = nxt
        nxt_k: dict[tuple[int, int, int, int], int] = {}
        for r in rects:
            key = tuple(r)
            if key in open_k:
                out[open_k[key]][5] = k
                nxt_k[key] = open_k[key]  # type: ignore[index]
            else:
                out.append([r[0], r[1], r[2], r[3], k, k])
                nxt_k[key] = len(out) - 1  # type: ignore[index]
        open_k = nxt_k  # type: ignore[assignment]
    return [(b[0] + 1, b[1] + 1, b[2] + 1, b[3] + 1, b[4] + 1, b[5] + 1) for b in out]


def apply_multipliers(
    text: str,
    edits: Sequence[MultiplierEdit],
    *,
    region_arrays: RegionArrays | None = None,
    region_form: Literal["auto", "box"] = "auto",
) -> tuple[str, list[str]]:
    """The deck text with the edits written at the end of the GRID section (after the property arrays, before ``EDIT``, or ``PROPS`` when
    there is no ``EDIT``), in the order given, and a note per edit.

    * Layers ``K1..K2``: ``MULTIPLY`` (``ADD`` for porosity in add mode) over the box of those layers. No region and no layers: the whole grid.
    * A region of ``MULTNUM``, ``FLUXNUM`` or ``OPERNUM``: ``MULTIREG`` (``ADDREG``) with its letter, the form OPM Flow takes.
    * A region of any other keyword (``FIPNUM``, ``SATNUM``, ...; OPM Flow's ``MULTIREG`` refuses them, and they are given after GRID): the
      region's cells as boxes, which needs ``region_arrays`` (:func:`read_region_arrays` of the deck). ``region_form="box"`` writes every
      region this way.

    ``ValueError`` for an edit that cannot be written; ``DeckError`` for a text with no GRID section followed by another section."""
    for e in edits:
        _check_edit(e)
    lines = list(_SECTION_LINE.finditer(text))
    grid = next((i for i, m in enumerate(lines) if m.group(1).upper() == "GRID"), None)
    if grid is None:
        raise DeckError("the deck has no GRID section")
    after = next((m for m in lines[grid + 1 :] if m.group(1).upper() != "GRID"), None)
    if after is None:
        raise DeckError(
            "the GRID section is not followed by EDIT or PROPS in the deck's main file"
        )
    at = _line_start(text, after.start(1))

    blocks: list[tuple[str, list[str]]] = []
    notes: list[str] = []
    for e in edits:
        op = "x" if e.mode == "multiply" else "+"
        value = _num(float(e.value))
        if e.region_keyword is None:
            keyword = "MULTIPLY" if e.mode == "multiply" else "ADD"
            if e.k_range is None:
                recs = [f" '{e.prop}' {value} /\n"]
                notes.append(f"{e.prop} {op}{value} over the whole grid ({keyword}).")
            else:
                recs = [f" '{e.prop}' {value} 1* 1* 1* 1* {e.k_range[0]} {e.k_range[1]} /\n"]
                notes.append(
                    f"{e.prop} {op}{value} in layers {e.k_range[0]}-{e.k_range[1]} ({keyword} over a box)."
                )
        else:
            region = e.region_keyword.upper()
            if region in REGION_LETTERS and region_form == "auto":
                keyword = "MULTIREG" if e.mode == "multiply" else "ADDREG"
                recs = [f" '{e.prop}' {value} {e.region_id} '{REGION_LETTERS[region]}' /\n"]
                notes.append(f"{e.prop} {op}{value} in {region} {e.region_id} ({keyword}).")
            else:
                arrays = region_arrays.arrays if region_arrays is not None else {}
                dims = region_arrays.dims if region_arrays is not None else None
                if region not in arrays or dims is None:
                    raise ValueError(
                        f"{region} {e.region_id}: written as boxes, which needs the {region} array (read_region_arrays of the deck)"
                    )
                if arrays[region].size != dims[0] * dims[1] * dims[2]:
                    raise ValueError(
                        f"{region} has {arrays[region].size} values, the grid {dims[0] * dims[1] * dims[2]}"
                    )
                boxes = _boxes(arrays[region], dims, int(e.region_id))  # type: ignore[arg-type]
                if not boxes:
                    raise ValueError(f"{region} {e.region_id} has no cells")
                keyword = "MULTIPLY" if e.mode == "multiply" else "ADD"
                recs = [f" '{e.prop}' {value} {' '.join(str(v) for v in b)} /\n" for b in boxes]
                why = (
                    "OPM Flow's MULTIREG takes only MULTNUM, FLUXNUM or OPERNUM"
                    if region not in REGION_LETTERS
                    else "the box form was asked for"
                )
                notes.append(
                    f"{e.prop} {op}{value} in {region} {e.region_id}: {why}, so the region is written as {len(boxes)} box(es) ({keyword})."
                )
        if blocks and blocks[-1][0] == keyword:
            blocks[-1][1].extend(recs)
        else:
            blocks.append((keyword, list(recs)))
    inserted = "".join(f"{kw}\n" + "".join(recs) + "/\n" for kw, recs in blocks)
    lead = "" if at == 0 or text[at - 1] == "\n" else "\n"
    return text[:at] + (lead + inserted).replace("\n", _newline(text)) + text[at:], notes
