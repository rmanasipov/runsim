"""
A reader for the part of the Eclipse deck language the adapters can run: two-phase (water-oil, dead oil)
decks with block or corner-point grids, explicit initial state, vertical wells and rate/BHP controls.

It is a whitelist. A keyword that is not understood is refused by name (``DeckError``), never skipped, so a
deck either runs as written or says why not. Keywords that do not change the physics (reporting, output
options) are recognised and ignored. Pure Python; no simulator needed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

__all__ = [
    "Connection",
    "DeckCase",
    "DeckError",
    "Event",
    "Grid",
    "Well",
    "parse",
    "read_keywords",
]


class DeckError(ValueError):
    """The deck uses something the adapters do not support, or is malformed. The message names it."""


# ── keyword classes ───────────────────────────────────────────────────────────

SECTIONS = {"RUNSPEC", "GRID", "EDIT", "PROPS", "REGIONS", "SOLUTION", "SCHEDULE"}
FLAGS = {
    "OIL",
    "WATER",
    "GAS",
    "DISGAS",
    "VAPOIL",
    "METRIC",
    "FIELD",
    "LAB",
    "NOECHO",
    "ECHO",
    "INIT",
    "UNIFOUT",
    "UNIFIN",
    "FMTOUT",
    "FMTIN",
    "END",
    "NOSIM",
    "RPTONLY",
}
ARRAYS = {
    "DX",
    "DY",
    "DZ",
    "TOPS",
    "COORD",
    "ZCORN",
    "ACTNUM",
    "PORO",
    "PERMX",
    "PERMY",
    "PERMZ",
    "NTG",
    "PRESSURE",
    "SWAT",
    "SGAS",
    "RS",
    "TSTEP",
    "MAPAXES",
}
RECORDS_UNTERMINATED = {
    "DIMENS",
    "START",
    "SWOF",
    "SGOF",
    "PVTW",
    "PVCDO",
    "PVDO",
    "PVDG",
    "PVTO",
    "DENSITY",
    "ROCK",
    "EQUIL",
    "TABDIMS",
    "WELLDIMS",
    "EQLDIMS",
    "REGDIMS",
    "GRIDUNIT",
    "RPTRST",
    "RPTSCHED",
    "RPTSOL",
    "RPTGRID",
    "RPTPROPS",
    "NSTACK",
    "NUPCOL",
    "SKIPREST",
    "OUTSOL",
}
RECORDS_TERMINATED = {"WELSPECS", "COMPDAT", "WCONINJE", "WCONPROD", "WELOPEN", "DATES"}
IGNORED = {
    "TITLE",
    "RPTRST",
    "RPTSCHED",
    "RPTSOL",
    "RPTGRID",
    "RPTPROPS",
    "NSTACK",
    "NUPCOL",
    "SKIPREST",
    "OUTSOL",
    "TABDIMS",
    "WELLDIMS",
    "EQLDIMS",
    "REGDIMS",
    "GRIDUNIT",
    "MAPAXES",
    "NOECHO",
    "ECHO",
    "UNIFOUT",
    "UNIFIN",
    "FMTOUT",
    "FMTIN",
    "INIT",
    "RPTONLY",
    "SUMMARY",
    "EDIT",
    "REGIONS",
}
MONTHS = {
    m: i + 1
    for i, m in enumerate(
        ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    )
}
MONTHS["JLY"] = MONTHS["JUL"]  # the other Eclipse spelling of July

_TOKEN = re.compile(r"'[^']*'|/|[^\s/']+")


@dataclass
class _Tok:
    text: str
    quoted: bool = False
    line: int = 0
    pos: int = 0  # where the token starts in the text (quotes included) and where it ends, for text-level edits
    end: int = 0

    @property
    def is_slash(self) -> bool:
        return self.text == "/" and not self.quoted


def _tokenize(text: str) -> list[_Tok]:
    out: list[_Tok] = []
    offset = 0
    for number, raw in enumerate(text.splitlines(keepends=True), 1):
        line = re.sub(r"--.*$", "", raw) if "'" not in raw else _strip_comment(raw)
        for m in _TOKEN.finditer(line):
            t = m.group(0)
            a, b = offset + m.start(), offset + m.end()
            out.append(
                _Tok(t[1:-1], True, number, a, b)
                if t.startswith("'")
                else _Tok(t, False, number, a, b)
            )
            if t == "/":  # what follows a record's slash on its line is a comment ("/  Garn 3")
                break
        offset += len(raw)
    return out


def _strip_comment(line: str) -> str:
    quote = False
    for i, ch in enumerate(line):
        if ch == "'":
            quote = not quote
        elif not quote and line.startswith("--", i):
            return line[:i]
    return line


def _alpha(tok: _Tok) -> bool:
    """A bare word that can start a keyword (not a number, a repeat like 3*0.1, or a quoted string)."""
    return not tok.quoted and re.match(r"^[A-Za-z][A-Za-z0-9_]*$", tok.text) is not None


def read_keywords(
    path: str | Path, *, also: Iterable[str] = (), can_read: Callable[[Path], bool] | None = None
) -> list[tuple[str, list[list[_Tok]]]]:
    """The deck as ``(keyword, records)`` pairs, INCLUDE files followed. It is the reader :func:`parse` uses, so it refuses a keyword it does not
    know. ``also`` names keywords to read as a list of '/'-terminated records ended by an empty one (for a reader of its own, such as the history in
    ``WCONHIST``); ``can_read`` is asked about every INCLUDE file and one it refuses is skipped."""
    return _read_keywords(Path(path), also=frozenset(k.upper() for k in also), can_read=can_read)


def _read_keywords(
    path: Path,
    seen: tuple[Path, ...] = (),
    *,
    also: frozenset[str] = frozenset(),
    can_read: Callable[[Path], bool] | None = None,
) -> list[tuple[str, list[list[_Tok]]]]:
    path = path.resolve()
    if path in seen:
        raise DeckError(f"INCLUDE loop at {path.name}")
    try:
        tokens = _tokenize(path.read_text())
    except OSError as exc:
        raise DeckError(f"cannot read {path}: {exc.strerror}") from exc
    out: list[tuple[str, list[list[_Tok]]]] = []
    i = 0
    n = len(tokens)

    def record(j: int) -> tuple[list[_Tok], int]:
        rec: list[_Tok] = []
        while j < n and not tokens[j].is_slash:
            rec.append(tokens[j])
            j += 1
        if j >= n:
            raise DeckError("a record is missing its closing '/'")
        return rec, j + 1

    while i < n:
        tok = tokens[i]
        if tok.is_slash:
            i += 1
            continue
        if not _alpha(tok):
            raise DeckError(f"expected a keyword, found '{tok.text}'")
        kw = tok.text.upper()
        i += 1
        if kw == "INCLUDE":
            rec, i = record(i)
            if not rec:
                raise DeckError("INCLUDE without a file name")
            included = path.parent / rec[0].text
            if can_read is None or can_read(included):
                out.extend(_read_keywords(included, (*seen, path), also=also, can_read=can_read))
            continue
        if kw == "TITLE":  # one free-text line, no terminator
            if i < n:
                line = tokens[i].line
                while i < n and tokens[i].line == line:
                    i += 1
            continue
        if kw == "SUMMARY":  # nothing in it changes the physics: skip to SCHEDULE
            while i < n and not (_alpha(tokens[i]) and tokens[i].text.upper() == "SCHEDULE"):
                i += 1
            continue
        if kw in SECTIONS or kw in FLAGS:
            out.append((kw, []))
        elif kw in ARRAYS:
            rec, i = record(i)
            out.append((kw, [rec]))
        elif kw in RECORDS_TERMINATED or kw in also:
            recs: list[list[_Tok]] = []
            while True:
                rec, i = record(i)
                if not rec:
                    break
                recs.append(rec)
            out.append((kw, recs))
        elif kw in RECORDS_UNTERMINATED:
            recs = []
            while i < n:
                rec, i = record(i)
                recs.append(rec)
                if i >= n or _alpha(tokens[i]):  # the next bare word starts the next keyword
                    break
            out.append((kw, recs))
        else:
            raise DeckError(f"unsupported keyword {kw}")
    return out


# ── values ────────────────────────────────────────────────────────────────────


def _numbers(rec: list[_Tok], keyword: str) -> list[float | None]:
    """Numbers of a record; ``n*v`` repeats, ``n*`` / ``*`` are defaults (None)."""
    out: list[float | None] = []
    for t in rec:
        if t.quoted:
            raise DeckError(f"{keyword}: unexpected text '{t.text}' where a number belongs")
        if "*" in t.text:
            cnt, _, val = t.text.partition("*")
            try:
                k = int(cnt) if cnt else 1
                v = float(val) if val else None
            except ValueError as exc:
                raise DeckError(f"{keyword}: cannot read '{t.text}'") from exc
            out.extend([v] * k)
        else:
            try:
                out.append(float(t.text))
            except ValueError as exc:
                raise DeckError(f"{keyword}: cannot read '{t.text}' as a number") from exc
    return out


def _array(rec: list[_Tok], keyword: str, size: int | None = None) -> np.ndarray:
    vals = _numbers(rec, keyword)
    if any(v is None for v in vals):
        raise DeckError(f"{keyword}: default values are not allowed in an array")
    arr = np.asarray(vals, dtype=np.float64)
    if size is not None and arr.size != size:
        raise DeckError(f"{keyword} has {arr.size} values, the grid needs {size}")
    return arr


def _fields(rec: list[_Tok], count: int) -> list[_Tok | None]:
    """Record fields padded to ``count``; ``n*`` defaults become None."""
    out: list[_Tok | None] = []
    for t in rec:
        if not t.quoted and re.fullmatch(r"\d*\*", t.text):
            out.extend([None] * (int(t.text[:-1]) if len(t.text) > 1 else 1))
        else:
            out.append(t)
    return out + [None] * (count - len(out))


def _num(tok: _Tok | None, default: float | None = None) -> float | None:
    return default if tok is None else float(tok.text)


# ── the case ──────────────────────────────────────────────────────────────────


@dataclass
class Grid:
    dims: tuple[int, int, int]
    kind: str  # "block" (DX/DY/DZ/TOPS) | "corner_point" (COORD/ZCORN)
    arrays: dict[str, np.ndarray]  # dx dy dz tops | coord zcorn   (deck order, deck units)
    actnum: np.ndarray  # (n,) int, natural order, i fastest
    poro: np.ndarray
    permx: np.ndarray
    permy: np.ndarray
    permz: np.ndarray
    ntg: np.ndarray

    @property
    def n(self) -> int:
        return self.dims[0] * self.dims[1] * self.dims[2]


@dataclass
class Connection:
    i: int  # 0-based
    j: int
    k: int
    cf: float | None = None  # transmissibility factor from COMPDAT, deck units; None = Peaceman
    diameter: float | None = None  # wellbore diameter, deck length unit; None = the default
    skin: float = 0.0


@dataclass
class Well:
    name: str
    i: int  # 0-based head cell
    j: int
    connections: list[Connection] = field(default_factory=list)


@dataclass
class Event:
    """A change of well control at a time (days from START)."""

    time: float
    keyword: str  # WCONINJE | WCONPROD | WELOPEN
    well: str
    fields: dict[str, float | str | None]


@dataclass
class DeckCase:
    name: str
    unit_system: str  # metric | field | lab
    start: datetime
    phases: tuple[str, ...]
    grid: Grid
    swof: np.ndarray  # columns sw, krw, krow, pcow
    pvtw: tuple[float, float, float, float, float]  # pref, bw, cw, visc, viscosibility
    pvcdo: (
        tuple[float, float, float, float, float] | None
    )  # oil: pref, bo, co, visc, viscosibility (None with PVDO/PVTO)
    density: tuple[float, float, float]  # oil, water, gas (surface)
    rock: tuple[float, float]  # pref, compressibility
    pressure: np.ndarray  # (n,) initial (oil pressure)
    swat: np.ndarray
    wells: dict[str, Well]
    events: list[Event]
    report_times: list[float]  # end of each report step, days from START
    # gas phase and other oil PVT (all None/False for a water-oil deck with PVCDO)
    pvdo: np.ndarray | None = None  # dead oil table: p, bo, mu
    pvto: list[tuple[float, np.ndarray]] | None = (
        None  # live oil: (rs, rows of p, bo, mu), ascending rs
    )
    pvdg: np.ndarray | None = None  # dry gas: p, bg, mu
    sgof: np.ndarray | None = None  # sg, krg, krog, pcog
    disgas: bool = False  # dissolved gas in the oil
    sgas: np.ndarray | None = None  # initial gas saturation
    rs: np.ndarray | None = None  # initial dissolved gas-oil ratio

    @property
    def has_gas(self) -> bool:
        return "gas" in self.phases

    @property
    def end_time(self) -> float:
        return self.report_times[-1]


# ── parse ─────────────────────────────────────────────────────────────────────


def parse(path: str | Path) -> DeckCase:
    path = Path(path)
    kws = _read_keywords(path)
    seen = {k for k, _ in kws}
    data = {k: r for k, r in kws}

    def need(kw: str) -> list[list[_Tok]]:
        if kw not in data:
            raise DeckError(f"the deck has no {kw}")
        return data[kw]

    unit = next((u.lower() for u in ("METRIC", "FIELD", "LAB") if u in seen), "metric")
    phases = tuple(p.lower() for p in ("WATER", "OIL", "GAS") if p in seen)
    if phases not in (("water", "oil"), ("water", "oil", "gas")):
        raise DeckError("declare OIL and WATER, and GAS for a three-phase deck")
    for flag in ("VAPOIL",):
        if flag in seen:
            raise DeckError(f"unsupported keyword {flag}")
    has_gas = "gas" in phases
    disgas = "DISGAS" in seen
    if disgas and not has_gas:
        raise DeckError("DISGAS needs the GAS phase")

    dims_v = _numbers(need("DIMENS")[0], "DIMENS")
    nx, ny, nz = (int(v) for v in dims_v[:3])
    n = nx * ny * nz

    start = datetime(1983, 1, 1)
    if "START" in data:
        f = _fields(data["START"][0], 4)
        day, month, year = int(f[0].text), MONTHS[f[1].text.upper()[:3]], int(f[2].text)
        start = datetime(year, month, day)

    arrays: dict[str, np.ndarray] = {}
    if {"COORD", "ZCORN"} <= seen:
        kind = "corner_point"
        arrays["coord"] = _array(need("COORD")[0], "COORD", 6 * (nx + 1) * (ny + 1))
        arrays["zcorn"] = _array(need("ZCORN")[0], "ZCORN", 8 * n)
    elif {"DX", "DY", "DZ", "TOPS"} <= seen:
        kind = "block"
        for k in ("DX", "DY", "DZ"):
            arrays[k.lower()] = _array(need(k)[0], k, n)
        tops = _array(need("TOPS")[0], "TOPS")
        if tops.size == nx * ny:  # the top layer only: stack the others below it
            dz = arrays["dz"].reshape((nz, ny, nx))
            stacked = np.empty((nz, ny, nx))
            stacked[0] = tops.reshape((ny, nx))
            for k in range(1, nz):
                stacked[k] = stacked[k - 1] + dz[k - 1]
            tops = stacked.ravel()
        if tops.size != n:
            raise DeckError(
                f"TOPS has {tops.size} values, the grid needs {n} (or {nx * ny} for the first layer)"
            )
        arrays["tops"] = tops
    else:
        raise DeckError("the grid must be given as COORD+ZCORN or DX+DY+DZ+TOPS")

    actnum = (
        _array(need("ACTNUM")[0], "ACTNUM", n).astype(np.int64)
        if "ACTNUM" in seen
        else np.ones(n, np.int64)
    )
    poro = _array(need("PORO")[0], "PORO", n)
    permx = _array(need("PERMX")[0], "PERMX", n)
    permy = _array(need("PERMY")[0], "PERMY", n) if "PERMY" in seen else permx.copy()
    permz = _array(need("PERMZ")[0], "PERMZ", n) if "PERMZ" in seen else permx * 0.1
    ntg = _array(need("NTG")[0], "NTG", n) if "NTG" in seen else np.ones(n)
    grid = Grid((nx, ny, nz), kind, arrays, actnum, poro, permx, permy, permz, ntg)

    swof = _table(need("SWOF"), "SWOF", 4, "Sw, krw, krow, pcow")

    def five(kw: str) -> tuple[float, float, float, float, float]:
        v = _numbers(need(kw)[0], kw)
        if len(v) < 5 or any(x is None for x in v[:5]):
            raise DeckError(f"{kw} needs five values")
        return tuple(float(x) for x in v[:5])  # type: ignore[return-value]

    pvtw = five("PVTW")
    oil_pvt = [k for k in ("PVCDO", "PVDO", "PVTO") if k in seen]
    if len(oil_pvt) != 1:
        raise DeckError(
            "the oil needs exactly one of PVCDO, PVDO and PVTO"
            + (f" (found {', '.join(oil_pvt)})" if oil_pvt else "")
        )
    pvcdo = five("PVCDO") if "PVCDO" in seen else None
    pvdo = _table(need("PVDO"), "PVDO", 3, "p, Bo, viscosity") if "PVDO" in seen else None
    pvto = _pvto(need("PVTO")) if "PVTO" in seen else None
    if pvto is not None and not disgas and has_gas:
        raise DeckError("PVTO without DISGAS: use PVDO for oil with no dissolved gas")
    if disgas and pvto is None:
        raise DeckError("DISGAS needs PVTO")
    if pvto is not None and not has_gas:
        raise DeckError("PVTO needs the GAS phase; use PVCDO or PVDO for water-oil")
    pvdg = _table(need("PVDG"), "PVDG", 3, "p, Bg, viscosity") if has_gas else None
    sgof = _table(need("SGOF"), "SGOF", 4, "Sg, krg, krog, pcog") if has_gas else None
    dens = _numbers(need("DENSITY")[0], "DENSITY")
    rock = _numbers(need("ROCK")[0], "ROCK")

    for kw in ("EQUIL",):
        if kw in seen:
            raise DeckError(
                f"unsupported keyword {kw}: give the initial state with PRESSURE and SWAT"
                + (", SGAS and RS" if has_gas else "")
            )
    pressure = _array(need("PRESSURE")[0], "PRESSURE", n)
    swat = _array(need("SWAT")[0], "SWAT", n)
    sgas = (
        _array(data["SGAS"][0], "SGAS", n)
        if "SGAS" in seen
        else (np.zeros(n) if has_gas else None)
    )
    rs = _array(need("RS")[0], "RS", n) if "RS" in seen else None
    if disgas and rs is None:
        raise DeckError("DISGAS needs the initial RS")

    wells, events, report_times = _schedule(kws, grid, unit, start)
    if not report_times:
        raise DeckError("the schedule advances no time (TSTEP or DATES)")

    return DeckCase(
        name=path.stem,
        unit_system=unit,
        start=start,
        phases=phases,
        grid=grid,
        swof=swof,
        pvtw=pvtw,
        pvcdo=pvcdo,
        density=(
            float(dens[0]),
            float(dens[1]),
            float(dens[2]) if len(dens) > 2 and dens[2] is not None else 0.0,
        ),
        rock=(float(rock[0]), float(rock[1])),
        pressure=pressure,
        swat=swat,
        wells=wells,
        events=events,
        report_times=report_times,
        pvdo=pvdo,
        pvto=pvto,
        pvdg=pvdg,
        sgof=sgof,
        disgas=disgas,
        sgas=sgas,
        rs=rs,
    )


def _table(recs: list[list[_Tok]], kw: str, width: int, columns: str) -> np.ndarray:
    """A saturation or PVT table (one region): the reader splits on '/', and one table is one record."""
    if len(recs) > 1 and any(recs[1:]):
        raise DeckError(f"{kw} with several regions is not supported")
    rec = recs[0]
    if not rec or len(rec) % width:
        raise DeckError(f"{kw} rows need {width} columns: {columns}")
    return np.array(
        [[float(t.text) for t in rec[i : i + width]] for i in range(0, len(rec), width)],
        dtype=np.float64,
    )


def _pvto(recs: list[list[_Tok]]) -> list[tuple[float, np.ndarray]]:
    """Live oil: one record per Rs, ``rs p bo mu [p bo mu ...]``; the table ends with an empty record."""
    rows = [r for r in recs if r]
    if len(rows) != len(recs) - 1 or recs[-1]:
        if len(rows) != len(recs):
            raise DeckError("PVTO with several regions is not supported")
    out = []
    for rec in rows:
        if len(rec) < 4 or (len(rec) - 1) % 3:
            raise DeckError(
                "PVTO records need an Rs followed by rows of pressure, Bo and viscosity"
            )
        vals = [float(t.text) for t in rec]
        out.append((vals[0], np.array(vals[1:]).reshape(-1, 3)))
    if any(b[0] <= a[0] for a, b in zip(out, out[1:], strict=False)):
        raise DeckError("PVTO Rs values must increase")
    return out


def _schedule(
    kws, grid: Grid, unit: str, start: datetime
) -> tuple[dict[str, Well], list[Event], list[float]]:
    wells: dict[str, Well] = {}
    events: list[Event] = []
    report: list[float] = []
    now = 0.0
    in_schedule = False
    nx, ny, nz = grid.dims
    for kw, recs in kws:
        if kw == "SCHEDULE":
            in_schedule = True
            continue
        if not in_schedule or kw not in RECORDS_TERMINATED | {"TSTEP"}:
            continue
        if kw == "TSTEP":
            for v in _numbers(recs[0], "TSTEP"):
                now += float(v)
                report.append(now)
        elif kw == "DATES":
            for rec in recs:
                f = _fields(rec, 4)
                when = datetime(int(f[2].text), MONTHS[f[1].text.upper()[:3]], int(f[0].text))
                now = (when - start).total_seconds() / 86400.0
                report.append(now)
        elif kw == "WELSPECS":
            for rec in recs:
                f = _fields(rec, 4)
                wells[f[0].text] = Well(f[0].text, int(f[2].text) - 1, int(f[3].text) - 1)
        elif kw == "COMPDAT":
            for rec in recs:
                f = _fields(rec, 13)
                name = f[0].text
                if name not in wells:
                    raise DeckError(f"COMPDAT for unknown well {name}")
                i = int(f[1].text) - 1 if f[1] else wells[name].i
                j = int(f[2].text) - 1 if f[2] else wells[name].j
                k1, k2 = int(f[3].text) - 1, int(f[4].text) - 1
                if f[5] is not None and f[5].text.upper() != "OPEN":
                    raise DeckError("COMPDAT: only OPEN connections are supported")
                cf, diameter, skin = _num(f[7]), _num(f[8]), _num(f[10], 0.0)
                for k in range(k1, k2 + 1):
                    wells[name].connections.append(Connection(i, j, k, cf, diameter, skin))
        elif kw in ("WCONINJE", "WCONPROD"):
            for rec in recs:
                if kw == "WCONINJE":
                    f = _fields(rec, 8)
                    fields = {
                        "phase": f[1].text.upper() if f[1] else None,
                        "status": (f[2].text if f[2] else "OPEN").upper(),
                        "mode": f[3].text.upper() if f[3] else None,
                        "rate": _num(f[4]),
                        "resv": _num(f[5]),
                        "bhp": _num(f[6]),
                    }
                else:
                    f = _fields(rec, 9)
                    fields = {
                        "status": (f[1].text if f[1] else "OPEN").upper(),
                        "mode": f[2].text.upper() if f[2] else None,
                        "orat": _num(f[3]),
                        "wrat": _num(f[4]),
                        "grat": _num(f[5]),
                        "lrat": _num(f[6]),
                        "resv": _num(f[7]),
                        "bhp": _num(f[8], 1.0),
                    }
                for name in _names(f[0].text, wells):
                    events.append(Event(now, kw, name, dict(fields)))
        elif kw == "WELOPEN":
            for rec in recs:
                f = _fields(rec, 2)
                for name in _names(f[0].text, wells):
                    events.append(
                        Event(now, kw, name, {"status": f[1].text.upper() if f[1] else "OPEN"})
                    )
    return wells, events, report


def _names(pattern: str, wells: dict[str, Well]) -> list[str]:
    if "*" in pattern:
        rx = re.compile("^" + re.escape(pattern).replace(r"\*", ".*") + "$")
        out = [w for w in wells if rx.match(w)]
    else:
        out = [pattern] if pattern in wells else []
    if not out:
        raise DeckError(f"control for unknown well {pattern}")
    return out
