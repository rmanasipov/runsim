"""Read ``state_<n>.txt`` and ``wells.txt`` written by ``runsim_dumux_wo`` into an Export."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from runsim_adapters import cells
from runsim_adapters.deck import DeckCase
from runsim_adapters.eclipse.export import Export, WellInfo

DAY = 86400.0
BAR = 1e5


def _read_fluxes(work_dir: Path, n_steps: int, cells_g: np.ndarray, n_phases: int):
    """``flux_<n>.txt`` of every report, as (connections as indices into the active cells, flux (steps, phases, connections)), or (None, None)
    when the application did not write them (an older build) or the connections differ between reports."""
    files = [work_dir / f"flux_{i}.txt" for i in range(1, n_steps + 1)]
    if not all(f.exists() for f in files):
        return None, None
    first = np.loadtxt(files[0], ndmin=2)
    if first.size == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((n_steps, n_phases, 0))
    order = np.argsort(cells_g)
    where = lambda g: order[np.searchsorted(cells_g, g, sorter=order)]  # noqa: E731 - Cartesian number -> position in the active list
    pairs = first[:, :2].astype(np.int64)
    flux = []
    for f in files:
        arr = np.loadtxt(f, ndmin=2)
        if arr.shape != first.shape or not np.array_equal(arr[:, :2].astype(np.int64), pairs):
            return None, None
        flux.append(arr[:, 2 : 2 + n_phases].T)
    return np.stack([where(pairs[:, 0]), where(pairs[:, 1])], axis=1), np.stack(flux)


def _well_info(case: DeckCase, kinds: dict[str, str]) -> dict[str, WellInfo]:
    return {
        name: WellInfo(
            kinds.get(name, "producer"),
            np.array([[c.i, c.j, c.k] for c in w.connections], dtype=np.int64).reshape(-1, 3),
        )
        for name, w in case.wells.items()
        if w.connections
    }


def read_results(case: DeckCase, work_dir: Path, names: dict[str, str]) -> Export:
    g = case.grid
    nx, ny, nz = g.dims
    n_steps = len(case.report_times)

    states = []
    for i in range(1, n_steps + 1):
        arr = np.loadtxt(work_dir / f"state_{i}.txt", ndmin=2)
        states.append(arr)
    cells_g = states[0][:, 0].astype(np.int64)
    if any(not np.array_equal(s[:, 0].astype(np.int64), cells_g) for s in states):
        raise ValueError("the cell order changed between reports")
    pressure = np.stack([s[:, 1] for s in states])  # Pa, oil phase
    sw = np.stack([s[:, 2] for s in states])
    sg = np.stack([s[:, 3] for s in states])
    if case.has_gas:
        saturation = np.stack([sw, 1.0 - sw - sg, sg], axis=1)  # rows: water, oil, gas
        phases = ["water", "oil", "gas"]
    else:
        saturation = np.stack([sw, 1.0 - sw], axis=1)
        phases = ["water", "oil"]

    i = cells_g % nx
    j = (cells_g // nx) % ny
    k = cells_g // (nx * ny)
    corners = cells.corner_points(g)[cells_g]
    mid = corners.mean(axis=1)

    rows = defaultdict(list)
    for line in (work_dir / "wells.txt").read_text().splitlines():
        step, _time, name, kind, bhp, qw, qo, qg = line.split()
        rows[names[name]].append((int(step), kind, float(bhp), float(qw), float(qo), float(qg)))
    well_series: dict[str, dict[str, np.ndarray]] = {}
    zeros = lambda: np.zeros(n_steps)  # noqa: E731
    field = {
        k_: zeros() for k_ in ("FOPR", "FWPR", "FWIR", "FOPT", "FWPT", "FLPT", "FWIT")
    }  # rates, deck units (sm3/day)
    if case.has_gas:
        field.update({k_: zeros() for k_ in ("FGPR", "FGIR", "FGPT", "FGIT")})
    for real, items in rows.items():
        items.sort()
        if len(items) != n_steps:
            raise ValueError(f"well {real} has {len(items)} report rows, expected {n_steps}")
        bhp = np.array([r[2] for r in items]) / BAR
        qw = np.array([r[3] for r in items]) * DAY
        qo = np.array([r[4] for r in items]) * DAY
        qg = np.array([r[5] for r in items]) * DAY
        if items[0][1] == "injector":
            if qg.any():
                well_series[real] = {"WBHP": bhp, "WGIR": qg, "WGIT": zeros()}
                field["FGIR"] += qg
            else:
                well_series[real] = {"WBHP": bhp, "WWIR": qw, "WWIT": zeros()}
                field["FWIR"] += qw
        else:
            series = {
                "WBHP": bhp,
                "WOPR": qo,
                "WWPR": qw,
                "WLPR": qo + qw,
                "WOPT": zeros(),
                "WWPT": zeros(),
                "WLPT": zeros(),
            }
            if case.has_gas:
                series.update({"WGPR": qg, "WGPT": zeros()})
                field["FGPR"] += qg
            well_series[real] = series
            field["FOPR"] += qo
            field["FWPR"] += qw
    field["FLPR"] = field["FOPR"] + field["FWPR"]
    if case.has_gas:
        field["FGOR"] = np.divide(
            field["FGPR"], field["FOPR"], out=np.zeros(n_steps), where=field["FOPR"] > 0
        )

    geometry = (
        {"coord": g.arrays["coord"], "zcorn": g.arrays["zcorn"]}
        if g.kind == "corner_point"
        else {
            **{k_: g.arrays[k_].reshape(g.dims, order="F") for k_ in ("dx", "dy", "dz")},
            "tops": g.arrays["tops"],
        }
    )
    conn_cells, conn_flux = _read_fluxes(work_dir, n_steps, cells_g, len(phases))
    return Export(
        case=case.name,
        unit_system="metric",
        start=case.start,
        dims=g.dims,
        phases=phases,
        days=np.asarray(case.report_times, dtype=np.float64),
        active_ijk=np.stack([i, j, k], axis=1),
        pressure=pressure,
        saturation=saturation,
        poro=g.poro[cells_g],
        perm=np.stack([g.permx[cells_g], g.permy[cells_g], g.permz[cells_g]]) * cells.MD,
        volume=cells.cell_volumes(corners),
        depth=mid[:, 2],
        geometry_kind=g.kind if g.kind == "corner_point" else "block_centred",
        geometry=geometry,
        field_series=field,
        well_series=well_series,
        conn_cells=conn_cells,
        conn_flux=conn_flux,
        wells=_well_info(case, {real: items[0][1] for real, items in rows.items()}),
    )
