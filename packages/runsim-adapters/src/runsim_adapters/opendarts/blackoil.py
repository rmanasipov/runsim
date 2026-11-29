"""
The black-oil model: gas, oil and water with dissolved gas (live oil, dry gas), on open-darts' own black-oil
physics, which reads its fluid tables from a keyword file. This module writes that file from the deck.

open-darts counts components in kilograms here (its molar masses are 1), so a surface-volume rate is
``q [sm3/d] * surface density`` and reported rates convert back with the same densities. Its undersaturated-oil
treatment uses the slope of the last PVTO record for every record, as its flattened table format implies.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from runsim_adapters import cells
from runsim_adapters.deck import DeckCase, DeckError
from runsim_adapters.opendarts.common import (
    FIRST_DT,
    OBL_POINTS_BLACKOIL,
    Bundle,
    OpenDartsError,
    State,
)
from runsim_adapters.schedule import Control

STREAM_EPS = (
    1e-6  # an injected stream keeps this much of the other components (interior of the OBL axes)
)
Z_EPS = 1e-9
GAS, OIL, WATER = 0, 1, 2  # phase and component order in open-darts' black-oil physics


def _rows(name: str, rows: np.ndarray) -> list[str]:
    last = len(rows) - 1
    return [name] + [
        " " + " ".join(f"{v:.10g}" for v in r) + (" /" if i == last else "")
        for i, r in enumerate(rows)
    ]


def write_pvt(case: DeckCase, path: Path) -> None:
    """The fluid tables in the keyword format open-darts reads (metric, one row per line, a table ends with '/')."""
    rho_o, rho_w, rho_g = case.density
    pref, bw, cw, muw, vw = case.pvtw
    # PVTO is flattened: the saturated row of every record, then the undersaturated rows of the last record only
    flat = [(rs, *rec[0]) for rs, rec in case.pvto]
    last_rs, last = case.pvto[-1]
    flat += [(last_rs, *r) for r in last[1:]]
    lines = [
        "DENSITY",
        f" {rho_o:.10g} {rho_w:.10g} {rho_g:.10g} /",
        "PVTW",
        f" {pref:.10g} {bw:.10g} {cw:.10g} {muw:.10g} {vw:.10g} /",
        "ROCK",
        f" {case.rock[0]:.10g} {case.rock[1]:.10g} /",
    ]
    lines += (
        _rows("PVTO", np.array(flat))
        + _rows("PVDG", case.pvdg)
        + _rows("SWOF", case.swof)
        + _rows("SGOF", case.sgof)
    )
    path.write_text("\n".join(lines) + "\n")


def build(case: DeckCase, controls: list[Control], work: Path) -> Bundle:
    if not case.disgas:
        raise DeckError(
            "three-phase decks without DISGAS are not supported by the open-darts adapter (live oil only)"
        )
    if case.rs is None or case.sgas is None:
        raise DeckError("the initial RS and SGAS are needed")
    g = case.grid
    corners = cells.corner_points(g)
    wis = cells.peaceman_wi(case, corners)
    coord, zcorn = cells.to_corner_point(g)
    arrays = {
        "SPECGRID": np.array(g.dims, dtype=np.int32),
        "COORD": coord,
        "ZCORN": zcorn,
        "ACTNUM": g.actnum.astype(np.int32),
        "PORO": g.poro * g.ntg,
        "PERMX": g.permx * g.ntg,
        "PERMY": g.permy * g.ntg,
        "PERMZ": g.permz,
    }
    pvt = work / "case.pvt"
    write_pvt(case, pvt)
    rho_o_sc, rho_w_sc, rho_g_sc = case.density
    act = np.flatnonzero(g.actnum)

    # saturated Rs <-> bubble-point pressure from the first row of every PVTO record
    rs_sat = np.array([rs for rs, _ in case.pvto])
    p_sat = np.array([rec[0][0] for _, rec in case.pvto])

    pressures = [float(case.pressure.min())] + [
        c.target if c.mode == "BHP" else c.limit for c in controls if c.status == "OPEN"
    ]
    p_lo = max(float(min(pressures)) * 0.5, 1.0)
    p_hi = float(
        max(
            case.pressure.max(),
            *(c.target for c in controls if c.injector and c.mode == "BHP"),
            *(
                min(c.limit, 2.0 * case.pressure.max())
                for c in controls
                if c.injector and c.mode != "BHP"
            ),
            p_sat.max(),
        )
        * 1.1
    )

    try:
        from darts.models.darts_model import DartsModel
        from darts.physics.blackoil import BlackOil, BlackOilFluidProps
        from darts.reservoirs.cpg_reservoir import CPG_Reservoir
    except ImportError as exc:
        raise OpenDartsError(
            "this open-darts has no black-oil physics: version 1.2.0 or later is needed for gas"
        ) from exc

    fluid = BlackOilFluidProps(str(pvt))

    class Model(DartsModel):
        def __init__(self):
            super().__init__()
            self.reservoir = CPG_Reservoir(self.timer, arrays=arrays)
            idata = SimpleNamespace(
                fluid=fluid,
                obl=SimpleNamespace(
                    n_points=OBL_POINTS_BLACKOIL,
                    min_p=p_lo,
                    max_p=p_hi,
                    min_z=Z_EPS,
                    max_z=1.0 - Z_EPS,
                    min_t=None,
                    max_t=None,
                ),
            )
            self.physics = BlackOil(idata, self.timer, False)
            self.set_sim_params(
                first_ts=FIRST_DT,
                mult_ts=2.0,
                max_ts=10.0,
                runtime=1.0,
                tol_newton=1e-6,
                tol_linear=1e-9,
            )
            self.params.max_i_newton = 25
            self.timer.node["initialization"].stop()

        def set_wells(self, verbose=False):
            for name, well in case.wells.items():
                self.reservoir.add_well(name)
                for c, wi in zip(well.connections, wis[name], strict=True):
                    self.reservoir.add_perforation(
                        name,
                        cell_index=(c.i + 1, c.j + 1, c.k + 1),
                        well_index=float(wi / cells.CF_TO_SI),
                        well_indexD=0.0,
                    )

        def set_initial_conditions(self):
            n = self.reservoir.mesh.n_blocks
            nres = self.reservoir.mesh.n_res_blocks
            p = np.full(n, float(case.pressure[act].mean()))
            zg = np.zeros(n)
            zo = np.zeros(n)
            for i, cell in enumerate(act):
                p[i], zg[i], zo[i] = _initial_cell(
                    float(case.pressure[cell]),
                    float(case.swat[cell]),
                    float(case.sgas[cell]),
                    float(case.rs[cell]),
                )
            zg[nres:], zo[nres:], p[nres:] = (
                zg[0],
                zo[0],
                p[0],
            )  # well blocks take the first cell's state
            self.initial_values = {"pressure": p, "g": zg, "o": zo}
            super().set_initial_conditions()

        def set_well_controls(self):
            for w in self.reservoir.wells:
                apply(self.physics, w, None)

        def save_data_to_h5(self, kind):  # results are read from memory
            return

    def _initial_cell(p: float, sw: float, sg: float, rs: float) -> tuple[float, float, float]:
        """Pressure and the gas and oil mass fractions (open-darts' state) of a cell given sw, sg and Rs."""
        if sg > 0.0:  # free gas present: the oil is saturated at p
            rs = float(np.interp(p, p_sat, rs_sat))
            pbub = p
        else:
            pbub = min(float(np.interp(rs, rs_sat, p_sat)), p)
        xgo = rho_g_sc * rs / (rho_o_sc + rho_g_sc * rs)  # gas mass fraction of the oil phase
        rho_o = fluid.density["oil"].evaluate(p, pbub, xgo)
        rho_g = fluid.density["gas"].evaluate(p, pbub, xgo)
        rho_w = fluid.density["water"].evaluate(p, pbub, xgo)
        so = 1.0 - sw - sg
        m_o, m_g, m_w = so * rho_o, sg * rho_g, sw * rho_w
        total = m_o + m_g + m_w
        return p, (m_g + m_o * xgo) / total, m_o * (1.0 - xgo) / total

    def apply(physics, well, ctl: Control | None) -> None:
        injector = well.name in injectors
        phase = injectors.get(well.name, "WATER")
        stream = (
            [1.0 - 2.0 * STREAM_EPS, STREAM_EPS] if phase == "GAS" else [STREAM_EPS, STREAM_EPS]
        )
        iph = GAS if phase == "GAS" else WATER
        rho = rho_g_sc if phase == "GAS" else rho_w_sc
        if ctl is None or ctl.status != "OPEN":
            well.control = (
                physics.new_rate_inj(0.0, stream, iph)
                if injector
                else physics.new_rate_prod(0.0, OIL)
            )
            return
        if injector:
            if ctl.mode == "RATE":
                well.control = physics.new_rate_inj(ctl.target * rho, stream, iph)
                well.constraint = physics.new_bhp_inj(ctl.limit, stream)
            else:
                well.control = physics.new_bhp_inj(ctl.target, stream)
        else:
            well.control = physics.new_bhp_prod(ctl.target)

    injectors = {c.well: c.phase for c in controls if c.injector}

    def read_state(model) -> State:
        container = next(iter(model.physics.property_containers.values()))
        nres = model.reservoir.mesh.n_res_blocks
        nv = model.physics.n_vars
        x = np.array(model.physics.engine.X, copy=False)[: nres * nv].reshape(nres, nv)
        sw = np.empty(nres)
        sg = np.empty(nres)
        rs = np.empty(nres)
        for i in range(nres):
            container.evaluate(x[i])
            sg[i], sw[i] = container.sat[GAS], container.sat[WATER]
            if sg[i] > 0.0:
                rs[i] = float(np.interp(x[i][0], p_sat, rs_sat))
            else:
                zg, zo = x[i][1], x[i][2]
                xgo = zg / (zg + zo)
                rs[i] = rho_o_sc * xgo / (rho_g_sc * (1.0 - xgo))
        return State(x[:, 0] * 1e5, sw, sg, rs)

    def well_rates(data: dict, name: str, rows: slice, dts: np.ndarray, span: float) -> dict:
        def avg(key: str) -> float:
            return float((np.abs(data[f"{name} : {key}"][rows]) * dts).sum() / span)

        return {
            "bhp": float((data[f"{name} : BHP (bar)"][rows] * dts).sum() / span),
            "qg": avg("c 0 rate (Kmol/day)") / rho_g_sc,
            "qo": avg("c 1 rate (Kmol/day)") / rho_o_sc,
            "qw": avg("c 2 rate (Kmol/day)") / rho_w_sc,
        }

    return Bundle(Model, corners, apply, read_state, well_rates)
