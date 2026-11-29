"""
Write Eclipse-format files from an :class:`~runsim_adapters.eclipse.export.Export`.

The layout mirrors what OPM Flow writes (checked against a real OPM run): header keywords, the
``:+:+:+:+`` marker for field vectors, one ``SEQHDR``/``MINISTEP``/``PARAMS`` block per report step.

Files written, named after the case:
  .EGRID   COORD / ZCORN / ACTNUM          (only when the geometry could be derived)
  .INIT    PORV DEPTH PORO PERMX/Y/Z       (only with a grid)
  .UNRST   one state per report step       (only with a grid)
  .SMSPEC  .UNSMRY                         summary, always
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import resfo

from runsim_adapters.eclipse import geometry as geo
from runsim_adapters.eclipse import units as un
from runsim_adapters.eclipse.export import Export, WellInfo

#: cumulative keyword -> the rate it integrates (as in runsim: totals are recomputed from rates)
RATE_FOR_TOTAL = {
    "FGIT": "FGIR",
    "FWIT": "FWIR",
    "FOIT": "FOIR",
    "FLIT": "FLIR",
    "FGPT": "FGPR",
    "FWPT": "FWPR",
    "FOPT": "FOPR",
    "FLPT": "FLPR",
    "WGIT": "WGIR",
    "WWIT": "WWIR",
    "WOIT": "WOIR",
    "WLIT": "WLIR",
    "WGPT": "WGPR",
    "WWPT": "WWPR",
    "WOPT": "WOPR",
    "WLPT": "WLPR",
}
FIELD_WELL = ":+:+:+:+"
_OIL, _WATER, _GAS = 1, 2, 4  # INTEHEAD(15) phase bitmask
_NIWELZ, _NZWELZ, _NICONZ = (
    155,
    3,
    26,
)  # integers per well (IWEL), strings per well (ZWEL), integers per connection (ICON): as OPM writes them
_FLR = {"water": "WAT", "oil": "OIL", "gas": "GAS"}


class WriteResult(dict):
    """Paths written (by extension) plus human-readable notes."""

    def __init__(self) -> None:
        super().__init__()
        self.notes: list[str] = []


# ── helpers ───────────────────────────────────────────────────────────────────


def _chars(values: list[str], width: int = 8) -> np.ndarray:
    return np.array(
        [v.ljust(width)[:width].encode("ascii", "replace") for v in values], dtype=f"|S{width}"
    )


def _write(path: Path, items: list[tuple[str, np.ndarray]]) -> None:
    resfo.write(str(path), [(k.ljust(8), v) for k, v in items])


def _f32(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _intehead(exp: Export, system: un.UnitSystem, date) -> np.ndarray:
    a = np.zeros(411, dtype=np.int32)
    nx, ny, nz = exp.dims
    a[1] = 201802  # release id OPM writes; readers only compare against it
    a[2] = system.code
    a[8], a[9], a[10] = nx, ny, nz
    a[11] = exp.n_active
    a[14] = (
        (_OIL if "oil" in exp.phases else 0)
        | (_WATER if "water" in exp.phases else 0)
        | (_GAS if "gas" in exp.phases else 0)
    )
    a[64], a[65], a[66] = date.day, date.month, date.year
    if exp.wells:
        a[16] = len(exp.wells)
        a[17] = max(len(w.ijk) for w in exp.wells.values())
        a[24], a[27], a[32] = _NIWELZ, _NZWELZ, _NICONZ
    return a


def _logihead(exp: Export) -> np.ndarray:
    a = np.zeros(121, dtype=bool)
    a[0] = exp.rs is not None  # dissolved gas present
    return a


def recompute_totals(series: dict[str, np.ndarray], days: np.ndarray) -> dict[str, np.ndarray]:
    """Rebuild cumulative vectors as the time integral of their rate (JutulDarcy 0.3.x totals can be off)."""
    out = {k: np.asarray(v, dtype=float) for k, v in series.items()}
    if len(days) == 0:
        return out
    dt = np.diff(days, prepend=0.0)
    for total, rate in RATE_FOR_TOTAL.items():
        if total in out and rate in out:
            out[total] = np.cumsum(np.abs(out[rate]) * dt)
    return out


# ── geometry ──────────────────────────────────────────────────────────────────


def _pillars(exp: Export) -> geo.Pillars:
    g = exp.geometry
    if exp.geometry_kind == "corner_point":
        return geo.corner_point(g["coord"], g["zcorn"], exp.dims)
    if exp.geometry_kind == "block_centred":
        return geo.block_centred(g["dx"], g["dy"], g["dz"], g["tops"], exp.dims)
    raise geo.UnsupportedGeometry(exp.geometry_note or "no usable grid geometry in the deck")


def _cell_order(exp: Export) -> np.ndarray:
    """Permutation that sorts the simulator's cells into Eclipse natural order (i fastest)."""
    nx, ny, _ = exp.dims
    g = exp.active_ijk[:, 0] + nx * (exp.active_ijk[:, 1] + ny * exp.active_ijk[:, 2])
    return np.argsort(g, kind="stable")


# ── flows and wells (streamlines) ──────────────────────────────────────────────


def _flow_layout(exp: Export, order: np.ndarray):
    """
    Sort the connections into Eclipse's: for each standard (i, j or k +1) pair the lower cell and axis, the rest as non-neighbour pairs.
    Returns (rank, lower_cell[nstd], axis[nstd], sign[nstd], std_idx, nnc_idx, nnc_pairs 1-based global numbers) with ``rank`` the position of each
    simulator cell in natural active order.
    """
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    ijk = exp.active_ijk.astype(np.int64)
    a, b = exp.conn_cells[:, 0].astype(np.int64), exp.conn_cells[:, 1].astype(np.int64)
    d = ijk[b] - ijk[a]
    adjacent = np.abs(d).sum(axis=1) == 1
    axis = np.argmax(np.abs(d), axis=1)
    step = d[np.arange(len(a)), axis]
    lower = np.where(step > 0, a, b)
    sign = np.where(step > 0, 1.0, -1.0)
    nx, ny, _ = exp.dims
    g = lambda c: ijk[c, 0] + nx * (ijk[c, 1] + ny * ijk[c, 2]) + 1  # noqa: E731 - 1-based global cell number
    nnc = np.flatnonzero(~adjacent)
    pairs = (
        np.stack([g(a[nnc]), g(b[nnc])], axis=1) if nnc.size else np.zeros((0, 2), dtype=np.int32)
    )
    return (
        rank,
        lower[adjacent],
        axis[adjacent],
        sign[adjacent],
        np.flatnonzero(adjacent),
        nnc,
        pairs.astype(np.int32),
    )


def _flr_items(
    exp: Export, system: un.UnitSystem, order: np.ndarray, n: int
) -> list[tuple[str, np.ndarray]]:
    """FLR{WAT,OIL,GAS}{I,J,K}+ per active cell and FLR*N+ per non-neighbour pair, for report step ``n``, in rm3/day (rb/day in FIELD)."""
    rank, lower, axis, sign, std, nnc, _ = _flow_layout(exp, order)
    scale = 86400.0 / system.volume  # m3/s -> deck volume per day
    items: list[tuple[str, np.ndarray]] = []
    for p, phase in enumerate(exp.phases):
        flux = exp.conn_flux[n, p] * scale
        for ax, letter in enumerate("IJK"):
            plus = np.zeros(exp.n_active)
            sel = axis == ax
            np.add.at(plus, rank[lower[sel]], sign[sel] * flux[std][sel])
            items.append((f"FLR{_FLR[phase]}{letter}+", _f32(plus)))
        if nnc.size:
            items.append((f"FLR{_FLR[phase]}N+", _f32(flux[nnc])))
    return items


def _well_items(exp: Export) -> list[tuple[str, np.ndarray]]:
    names = list(exp.wells)
    ncw = max(len(w.ijk) for w in exp.wells.values())
    iwel = np.zeros(len(names) * _NIWELZ, dtype=np.int32)
    icon = np.zeros(len(names) * ncw * _NICONZ, dtype=np.int32)
    for w, name in enumerate(names):
        info: WellInfo = exp.wells[name]
        ijk = np.asarray(info.ijk, dtype=np.int64) + 1
        base = w * _NIWELZ
        iwel[base : base + 5] = [ijk[0, 0], ijk[0, 1], ijk[:, 2].min(), ijk[:, 2].max(), len(ijk)]
        iwel[base + 6] = 3 if info.kind == "injector" else 1  # water injector / producer
        iwel[base + 10] = 1  # open
        for c, (i, j, k) in enumerate(ijk):
            at = _NICONZ * (c + ncw * w)
            icon[at : at + 6] = [c + 1, i, j, k, 0, 1]
    zwel = _chars([s for name in names for s in (name, "", "")])
    return [("IWEL", iwel), ("ICON", icon), ("ZWEL", zwel)]


# ── files ─────────────────────────────────────────────────────────────────────


def _write_egrid(
    path: Path, exp: Export, system: un.UnitSystem, pillars: geo.Pillars, order: np.ndarray
) -> None:
    nx, ny, nz = exp.dims
    filehead = np.zeros(100, dtype=np.int32)
    filehead[0], filehead[1], filehead[6] = 3, 2007, 1
    gridhead = np.zeros(100, dtype=np.int32)
    gridhead[0], gridhead[1], gridhead[2], gridhead[3], gridhead[24] = 1, nx, ny, nz, 1
    _write(
        path,
        [
            ("FILEHEAD", filehead),
            ("GRIDUNIT", _chars([system.grid_unit, ""])),
            ("GRIDHEAD", gridhead),
            ("COORD", _f32(system.from_si_length(pillars.coord))),
            ("ZCORN", _f32(system.from_si_length(pillars.zcorn))),
            ("ACTNUM", geo.actnum_from_ijk(exp.dims, exp.active_ijk)),
            ("ENDGRID", np.zeros(0, dtype=np.int32)),
        ]
        + _nnc_items(exp, order),
    )


def _nnc_items(exp: Export, order: np.ndarray) -> list[tuple[str, np.ndarray]]:
    if exp.conn_cells is None:
        return []
    pairs = _flow_layout(exp, order)[6]
    if not len(pairs):
        return []
    head = np.zeros(10, dtype=np.int32)
    head[0] = len(pairs)
    return [("NNCHEAD", head), ("NNC1", pairs[:, 0].copy()), ("NNC2", pairs[:, 1].copy())]


def _write_init(path: Path, exp: Export, system: un.UnitSystem, order: np.ndarray) -> None:
    items: list[tuple[str, np.ndarray]] = [
        ("INTEHEAD", _intehead(exp, system, exp.start)),
        ("LOGIHEAD", _logihead(exp)),
        ("DOUBHEAD", np.zeros(229, dtype=np.float64)),
    ]
    if exp.volume is not None and exp.poro is not None:
        # OPM writes PORV for every cell of the grid (zero where inactive); the other arrays are active-only
        nx, ny, nz = exp.dims
        ijk = exp.active_ijk[order]
        full = np.zeros(nx * ny * nz, dtype=np.float64)
        full[ijk[:, 0] + nx * (ijk[:, 1] + ny * ijk[:, 2])] = system.from_si_volume(
            exp.poro * exp.volume
        )[order]
        items.append(("PORV", _f32(full)))
    if exp.depth is not None:
        items.append(("DEPTH", _f32(system.from_si_length(exp.depth)[order])))
    if exp.poro is not None:
        items.append(("PORO", _f32(exp.poro[order])))
    if exp.perm is not None:
        for row, name in enumerate(("PERMX", "PERMY", "PERMZ")):
            items.append((name, _f32(system.from_si_perm(exp.perm[row])[order])))
    _write(path, items)


def _write_unrst(path: Path, exp: Export, system: un.UnitSystem, order: np.ndarray) -> None:
    items: list[tuple[str, np.ndarray]] = []
    row = {p: i for i, p in enumerate(exp.phases)}
    for n in range(exp.n_steps):
        date = exp.start + timedelta(days=float(exp.days[n]))
        doub = np.zeros(229, dtype=np.float64)
        doub[0] = exp.days[n]
        items += [
            ("SEQNUM", np.array([n + 1], dtype=np.int32)),
            ("INTEHEAD", _intehead(exp, system, date)),
            ("LOGIHEAD", _logihead(exp)),
            ("DOUBHEAD", doub),
        ]
        if exp.wells:
            items += _well_items(exp)
        items += [
            ("STARTSOL", np.zeros(0, dtype=np.int32)),
            ("PRESSURE", _f32(system.from_si_pressure(exp.pressure[n])[order])),
        ]
        if "water" in row:
            items.append(("SWAT", _f32(exp.saturation[n, row["water"]][order])))
        if "gas" in row:
            items.append(("SGAS", _f32(exp.saturation[n, row["gas"]][order])))
        if "oil" in row:
            items.append(("SOIL", _f32(exp.saturation[n, row["oil"]][order])))
        if exp.rs is not None:
            items.append(("RS", _f32(exp.rs[n][order] * system.rs)))
        if exp.rv is not None:
            items.append(("RV", _f32(exp.rv[n][order] * system.rv)))
        if exp.conn_cells is not None and exp.conn_flux is not None:
            items += _flr_items(exp, system, order, n)
        items.append(("ENDSOL", np.zeros(0, dtype=np.int32)))
    _write(path, items)


def _write_summary(
    smspec: Path, unsmry: Path, exp: Export, system: un.UnitSystem, notes: list[str]
) -> None:
    days = np.asarray(exp.days, dtype=float)
    vectors: list[tuple[str, str, np.ndarray]] = [  # (keyword, well/group name, values)
        ("TIME", FIELD_WELL, days),
        ("YEARS", FIELD_WELL, days / 365.25),
    ]
    field_series = recompute_totals(exp.field_series, days)
    for key in sorted(field_series):
        vectors.append((key, FIELD_WELL, field_series[key]))
    seen: dict[str, str] = {}
    for well in sorted(exp.well_series):
        short = well[:8]
        if short in seen and seen[short] != well:
            notes.append(
                f"well names {seen[short]!r} and {well!r} both truncate to {short!r} in summary files"
            )
        seen[short] = well
        series = recompute_totals(exp.well_series[well], days)
        for key in sorted(series):
            vectors.append((key, short, series[key]))

    n = len(vectors)
    nx, ny, nz = exp.dims
    _write(
        smspec,
        [
            ("INTEHEAD", np.array([system.code, 100], dtype=np.int32)),
            ("RESTART", _chars([""] * 9)),
            ("DIMENS", np.array([n, nx, ny, nz, 0, 0], dtype=np.int32)),
            ("KEYWORDS", _chars([k for k, _, _ in vectors])),
            ("WGNAMES", _chars([w for _, w, _ in vectors])),
            ("NUMS", np.zeros(n, dtype=np.int32)),
            ("UNITS", _chars([un.summary_unit(k, system.name) for k, _, _ in vectors])),
            (
                "STARTDAT",
                np.array(
                    [
                        exp.start.day,
                        exp.start.month,
                        exp.start.year,
                        exp.start.hour,
                        exp.start.minute,
                        exp.start.second,
                    ],
                    dtype=np.int32,
                ),
            ),
        ],
    )
    data = np.nan_to_num(
        np.column_stack([v for _, _, v in vectors]).astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    blocks: list[tuple[str, np.ndarray]] = []
    for i in range(exp.n_steps):
        blocks += [
            ("SEQHDR", np.array([i + 1], dtype=np.int32)),
            ("MINISTEP", np.array([i], dtype=np.int32)),
            ("PARAMS", np.ascontiguousarray(data[i])),
        ]
    _write(unsmry, blocks)


# ── entry point ───────────────────────────────────────────────────────────────


def write_eclipse(exp: Export, out_dir: Path, name: str | None = None) -> WriteResult:
    """
    Write the Eclipse files for ``exp`` into ``out_dir``. Never raises for unsupported geometry:
    the summary files are written regardless and a note says why the grid files are missing.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    base = name or exp.case
    system = un.get(exp.unit_system)
    result = WriteResult()

    _write_summary(
        out_dir / f"{base}.SMSPEC", out_dir / f"{base}.UNSMRY", exp, system, result.notes
    )
    result["SMSPEC"], result["UNSMRY"] = (
        str(out_dir / f"{base}.SMSPEC"),
        str(out_dir / f"{base}.UNSMRY"),
    )

    try:
        pillars = _pillars(exp)
    except geo.UnsupportedGeometry as exc:
        result.notes.append(f"No grid files written: {exc}")
        return result
    result.notes += pillars.notes

    order = _cell_order(exp)
    _write_egrid(out_dir / f"{base}.EGRID", exp, system, pillars, order)
    _write_init(out_dir / f"{base}.INIT", exp, system, order)
    _write_unrst(out_dir / f"{base}.UNRST", exp, system, order)
    for ext in ("EGRID", "INIT", "UNRST"):
        result[ext] = str(out_dir / f"{base}.{ext}")
    return result
