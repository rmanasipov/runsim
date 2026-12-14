"""Write the input file of ``runsim_dumux_wo`` from a deck: fluids, saturation functions, wells, schedule."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from runsim.adapters import cells, convert
from runsim.adapters.deck import DeckCase, DeckError
from runsim.adapters.schedule import resolve_controls

DAY = 86400.0
BAR = 1e5
NO_LIMIT = (
    1e6  # bar: beyond any pressure, and small enough to stay a sane number in the input file
)


def _vec(values) -> str:
    return " ".join(f"{float(v):.12g}" for v in values)


def _controls(case: DeckCase) -> list[dict]:
    """The schedule in SI: rates in surface m3/s, pressures in Pa, times in seconds."""
    return [
        {
            "time": c.time * DAY,
            "well": c.well,
            "status": c.status,
            "mode": c.mode,
            "phase": c.phase,
            "target": c.target / DAY if c.mode != "BHP" else c.target * BAR,
            "limit": min(c.limit, NO_LIMIT) * BAR,
        }
        for c in resolve_controls(case)
    ]


def check_supported(case: DeckCase) -> None:
    """What the DuMux applications cannot take, named."""
    if case.disgas:
        raise DeckError(
            "unsupported keyword DISGAS: DuMux models gas as a separate phase that does not dissolve in the oil"
        )
    if case.pvcdo is None:
        raise DeckError("unsupported oil PVT: DuMux takes PVCDO (PVDO and PVTO are not supported)")


def write_input(
    case: DeckCase,
    deck_path: Path,
    out_dir: Path,
    *,
    max_dt_days: float = 10.0,
    deck_unit_system: str = "metric",
) -> tuple[Path, dict[str, str]]:
    """
    Write ``params.input`` into ``out_dir`` (the deck must be inside it; paths in the file are relative to it, so
    the same directory can be mounted anywhere). Returns the file's path and the map from the names used inside
    DuMux (W0, W1, ...) to the deck's well names. Raises :class:`DeckError` for anything DuMux cannot take.

    ``case`` is in metric units. ``deck_unit_system`` is the deck's own: the application reads the initial pressure
    straight from the deck file, in the deck's units, and needs the factor to bar.
    """
    try:
        deck_rel = deck_path.resolve().relative_to(out_dir.resolve())
    except ValueError as exc:
        raise DeckError(
            f"the deck {deck_path} must be inside the work directory {out_dir}"
        ) from exc
    if case.unit_system != "metric":
        raise DeckError(f"unit system {case.unit_system.upper()} is not supported yet; use METRIC")
    check_supported(case)
    out_dir.mkdir(parents=True, exist_ok=True)
    corners = cells.corner_points(case.grid)
    wis = cells.peaceman_wi(case, corners)
    centre_z = corners[:, :, 2].mean(axis=1)
    nx, ny, _ = case.grid.dims
    names = {f"W{i}": n for i, n in enumerate(case.wells)}
    controls = _controls(case)

    pref_w, bw, cw, muw, _ = case.pvtw
    pref_o, bo, co, muo, _ = case.pvcdo
    rho_o, rho_w, _ = case.density
    rock_pref, rock_c = case.rock
    swof = case.swof

    lines = [
        "[Grid]",
        f"File = {deck_rel}",
        "",
        "[Deck]",
        f"PressureToBar = {convert.PSI if deck_unit_system == 'field' else 1.0:.12g}",
        f"Phases = {3 if case.has_gas else 2}",
        "",
        "[TimeLoop]",
        f"DtInitial = {min(DAY, case.report_times[0] * DAY / 10):.6g}",
        f"MaxTimeStepSize = {max_dt_days * DAY:.6g}",
        "",
        "[Report]",
        f"Times = {_vec(np.asarray(case.report_times) * DAY)}",
        "",
        "[Output]",
        "Directory = .",
        "",
        "[SpatialParams]",
        f"RockReferencePressure = {rock_pref * BAR:.12g}",
        f"RockCompressibility = {rock_c / BAR:.12g}",
        f"SwData = {_vec(swof[:, 0])}",
        f"KrwData = {_vec(swof[:, 1])}",
        f"KrnData = {_vec(swof[:, 2])}",
        f"PcData = {_vec(swof[:, 3] * BAR)}",
        *(
            [
                f"SgData = {_vec(case.sgof[:, 0])}",
                f"KrgData = {_vec(case.sgof[:, 1])}",
                f"KrogData = {_vec(case.sgof[:, 2])}",
                f"PcgData = {_vec(case.sgof[:, 3] * BAR)}",
            ]
            if case.has_gas
            else []
        ),
        "",
        "[0.Component]",
        "Name = water",
        "MolarMass = 0.018",
        f"SurfaceDensity = {rho_w:.12g}",
        f"FormationVolumeFactor = {bw:.12g}",
        f"ReferencePressure = {pref_w * BAR:.12g}",
        f"Compressibility = {cw / BAR:.12g}",
        f"LiquidDynamicViscosity = {muw * 1e-3:.12g}",
        "",
        "[1.Component]",
        "Name = oil",
        "MolarMass = 0.2",
        f"SurfaceDensity = {rho_o:.12g}",
        f"FormationVolumeFactor = {bo:.12g}",
        f"ReferencePressure = {pref_o * BAR:.12g}",
        f"Compressibility = {co / BAR:.12g}",
        f"LiquidDynamicViscosity = {muo * 1e-3:.12g}",
        "",
        *(
            [
                "[2.Component]",
                "Name = gas",
                "MolarMass = 0.02",
                f"SurfaceDensity = {case.density[2]:.12g}",
                f"PressureData = {_vec(case.pvdg[:, 0] * BAR)}",
                f"BgData = {_vec(case.pvdg[:, 1])}",
                f"ViscosityData = {_vec(case.pvdg[:, 2] * 1e-3)}",
                "",
            ]
            if case.has_gas
            else []
        ),
        "[Wells]",
        f"Names = {' '.join(names)}",
        "",
    ]
    injector = {c.well for c in resolve_controls(case) if c.injector}
    for inner, real in names.items():
        w = case.wells[real]
        glob = [c.i + nx * (c.j + ny * c.k) for c in w.connections]
        depth = [centre_z[g] for g in glob]
        lines += [
            f"[Wells.{inner}]",
            f"Type = {'injector' if real in injector else 'producer'}",
            f"Cells = {' '.join(map(str, glob))}",
            f"WI = {_vec(wis[real])}",
            f"Depth = {_vec(depth)}",
            f"RefDepth = {depth[0]:.12g}",
            "",
        ]
    inv = {v: k for k, v in names.items()}
    lines += [
        "[Events]",
        f"Time = {_vec(c['time'] for c in controls)}",
        f"Well = {' '.join(inv[c['well']] for c in controls)}",
        f"Status = {' '.join('OPEN' if c['status'] == 'OPEN' else 'SHUT' for c in controls)}",
        f"Mode = {' '.join(c['mode'] for c in controls)}",
        f"Phase = {' '.join(c['phase'] for c in controls)}",
        f"Target = {_vec(c['target'] for c in controls)}",
        f"BhpLimit = {_vec(c['limit'] for c in controls)}",
        "",
        "[Newton]",
        "Verbosity = 0",
        "",
    ]
    path = out_dir / "params.input"
    path.write_text("\n".join(lines))
    return path, names
