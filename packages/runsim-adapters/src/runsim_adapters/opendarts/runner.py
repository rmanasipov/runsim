"""
Run a deck with open-darts and return an :class:`~runsim_adapters.eclipse.export.Export`.

Two physics, chosen by the deck: water-oil (:mod:`.wateroil`) and black oil with dissolved gas
(:mod:`.blackoil`). Each builds a :class:`~.common.Bundle`; this module drives them: time stepping that ends
exactly on the report times, control changes between reports, and the result export.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

from runsim_adapters import cells, convert
from runsim_adapters import deck as deck_mod
from runsim_adapters.deck import DeckCase, DeckError
from runsim_adapters.eclipse.export import Export, WellInfo
from runsim_adapters.opendarts import blackoil, wateroil
from runsim_adapters.opendarts.common import (
    FIRST_DT,
    MIN_DT,
    Bundle,
    OpenDartsError,
    State,
    available,
    phase_fluxes,
)
from runsim_adapters.schedule import Control, resolve_controls

__all__ = ["OpenDartsError", "available", "run"]


def _check_controls(case: DeckCase, controls: list[Control]) -> None:
    allowed = ("BHP",) if case.has_gas else ("BHP", "ORAT")
    for c in controls:
        if not c.injector and c.mode not in allowed:
            raise DeckError(
                f"WCONPROD: control mode {c.mode} is not supported by the open-darts adapter"
                f" for {'three-phase' if case.has_gas else 'water-oil'} decks ({', '.join(allowed)})"
            )


def run(
    deck_path: str | Path,
    work_dir: str | Path,
    *,
    on_line: Callable[[str], None] | None = None,
    max_dt_days: float = 10.0,
) -> Export:
    ok, why = available()
    if not ok:
        raise OpenDartsError(why)
    emit = on_line or (lambda _l: None)
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    parsed = deck_mod.parse(deck_path)
    case = convert.to_metric(parsed)
    controls = resolve_controls(case)
    _check_controls(case, controls)
    bundle = (blackoil if case.has_gas else wateroil).build(case, controls, work)

    emit(f"Starting open-darts on {Path(deck_path).name}")
    cwd = os.getcwd()
    os.chdir(work)  # open-darts writes its logs and output next to the run
    try:
        model = bundle.model_class()
        model.init(platform="cpu")
        exp = _march(model, bundle, case, controls, emit, max_dt_days)
        return convert.export_in_deck_units(exp, parsed.unit_system)
    except (OpenDartsError, DeckError):
        raise
    except Exception as exc:  # noqa: BLE001 - the library raises assorted errors; the job needs one message
        raise OpenDartsError(f"open-darts failed: {type(exc).__name__}: {exc}") from exc
    finally:
        os.chdir(cwd)


def _step(model, t: float, dt: float, depth: int = 0) -> float:
    """One implicit step of exactly ``dt`` days; a step that does not converge is done as two halves."""
    if model.run_timestep(dt, t, verbose=False):
        model.physics.engine.t = t + dt
        return t + dt
    if dt < MIN_DT or depth > 12:
        raise OpenDartsError(f"Newton did not converge at t = {t:.4f} d with dt = {dt:.3g} d")
    t = _step(model, t, 0.5 * dt, depth + 1)
    return _step(model, t, 0.5 * dt, depth + 1)


def _march(
    model, bundle: Bundle, case: DeckCase, controls: list[Control], emit, max_dt_days: float
) -> Export:
    eng = model.physics.engine
    by_time: dict[float, list[Control]] = {}
    for c in controls:
        by_time.setdefault(c.time, []).append(c)
    wells = {w.name: w for w in model.reservoir.wells}
    times = list(case.report_times)

    def apply_due(now: float) -> None:
        for t_ev in sorted(k for k in by_time if k <= now + 1e-9):
            for c in by_time.pop(t_ev):
                bundle.apply(model.physics, wells[c.well], c)

    states: list[State] = []
    flows: list[tuple] = []
    depth = bundle.corners[np.flatnonzero(case.grid.actnum)].mean(axis=1)[:, 2]
    rows = []
    t = 0.0
    seen_rows = 0
    dt = FIRST_DT
    apply_due(0.0)
    for n, t_report in enumerate(times, start=1):
        while t < t_report - 1e-9:
            dt = min(dt, max_dt_days, t_report - t)
            t = _step(model, t, dt)
            dt *= 2.0
        states.append(bundle.read_state(model))
        flows.append(phase_fluxes(model, depth))
        data = {
            k: np.array(v, dtype=float) for k, v in eng.time_data.items()
        }  # a copy: the engine's buffers move
        rows.append((seen_rows, len(data["time"]), data))
        seen_rows = len(data["time"])
        emit(f"Report step {n}/{len(times)}: t = {t_report:.3f} days")
        apply_due(t_report)
        dt = FIRST_DT

    return _export(case, bundle, states, rows, times, flows)


def _export(case: DeckCase, bundle: Bundle, states: list[State], rows, times, flows) -> Export:
    g = case.grid
    nx, ny, _ = g.dims
    act = np.flatnonzero(g.actnum)
    n_steps = len(times)
    injector = {c.well: c.phase for c in resolve_controls(case) if c.injector}
    avg = {name: {"bhp": [], "qo": [], "qw": [], "qg": []} for name in case.wells}
    for n, (lo, hi, data) in enumerate(rows):
        t_lo = times[n - 1] if n else 0.0
        sel = slice(lo, hi)
        dts = np.diff(np.concatenate([[t_lo], data["time"][sel]]))
        span = max(float(dts.sum()), 1e-12)
        for name in case.wells:
            r = bundle.well_rates(data, name, sel, dts, span)
            for key in avg[name]:
                avg[name][key].append(r[key])

    zeros = lambda: np.zeros(n_steps)  # noqa: E731
    field = {k: zeros() for k in ("FOPR", "FWPR", "FWIR", "FOPT", "FWPT", "FLPT", "FWIT")}
    if case.has_gas:
        field.update({k: zeros() for k in ("FGPR", "FGIR", "FGPT", "FGIT")})
    well_series: dict[str, dict[str, np.ndarray]] = {}
    for name in case.wells:
        a = {k: np.asarray(v) for k, v in avg[name].items()}
        if name in injector:
            if injector[name] == "GAS":
                well_series[name] = {"WBHP": a["bhp"], "WGIR": a["qg"], "WGIT": zeros()}
                field["FGIR"] += a["qg"]
            else:
                well_series[name] = {"WBHP": a["bhp"], "WWIR": a["qw"], "WWIT": zeros()}
                field["FWIR"] += a["qw"]
        else:
            series = {
                "WBHP": a["bhp"],
                "WOPR": a["qo"],
                "WWPR": a["qw"],
                "WLPR": a["qo"] + a["qw"],
                "WOPT": zeros(),
                "WWPT": zeros(),
                "WLPT": zeros(),
            }
            if case.has_gas:
                series.update({"WGPR": a["qg"], "WGPT": zeros()})
                field["FGPR"] += a["qg"]
            well_series[name] = series
            field["FOPR"] += a["qo"]
            field["FWPR"] += a["qw"]
    field["FLPR"] = field["FOPR"] + field["FWPR"]
    if case.has_gas:
        with np.errstate(divide="ignore", invalid="ignore"):
            field["FGOR"] = np.where(
                field["FOPR"] > 0,
                field["FGPR"] / np.where(field["FOPR"] > 0, field["FOPR"], 1.0),
                0.0,
            )

    i = act % nx
    j = (act // nx) % ny
    k = act // (nx * ny)
    geometry = (
        {"coord": g.arrays["coord"], "zcorn": g.arrays["zcorn"]}
        if g.kind == "corner_point"
        else {
            **{key: g.arrays[key].reshape(g.dims, order="F") for key in ("dx", "dy", "dz")},
            "tops": g.arrays["tops"],
        }
    )
    c = bundle.corners[act]
    sw = np.stack([s.sw for s in states])
    if case.has_gas:
        sg = np.stack([s.sg for s in states])
        saturation = np.stack([sw, 1.0 - sw - sg, sg], axis=1)  # water, oil, gas
        phases = ["water", "oil", "gas"]
    else:
        saturation = np.stack([sw, 1.0 - sw], axis=1)
        phases = ["water", "oil"]
    rs = np.stack([s.rs for s in states]) if states[0].rs is not None else None
    conn_cells, conn_flux = _connections(flows, phases)
    wells = {
        name: WellInfo(
            "injector" if name in injector else "producer",
            np.array([[c.i, c.j, c.k] for c in w.connections], dtype=np.int64).reshape(-1, 3),
        )
        for name, w in case.wells.items()
        if w.connections
    }
    return Export(
        case=case.name,
        unit_system="metric",
        start=case.start,
        dims=g.dims,
        phases=phases,
        days=np.asarray(times, dtype=np.float64),
        active_ijk=np.stack([i, j, k], axis=1),
        pressure=np.stack([s.pressure_pa for s in states]),
        saturation=saturation,
        rs=rs,
        poro=g.poro[act],
        perm=np.stack([g.permx[act], g.permy[act], g.permz[act]]) * cells.MD,
        volume=cells.cell_volumes(c),
        depth=c.mean(axis=1)[:, 2],
        geometry_kind="corner_point" if g.kind == "corner_point" else "block_centred",
        geometry=geometry,
        field_series=field,
        well_series=well_series,
        conn_cells=conn_cells,
        conn_flux=conn_flux,
        wells=wells,
    )


_PHASE = {"wat": "water", "water": "water", "oil": "oil", "gas": "gas"}


def _connections(flows: list[tuple], phases: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(connections, flux (steps, phases, connections)) with the phases in the Export's order, from one :func:`phase_fluxes` per report."""
    cells_ = flows[0][0]
    names = [_PHASE[n] for n in flows[0][2]]
    order = [names.index(p) for p in phases]
    return cells_, np.stack([f[1][order] for f in flows])
