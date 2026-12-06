"""
The water-oil model: two components (water, oil) in a constant-K "compositional" physics, so that each stays in
its own phase.

Units inside open-darts: bar, days, mD, cP, kg/m3, kmol. Well rates are molar (kmol/day of the component), which
makes a surface-volume target exact: ``q [sm3/d] * surface density / molar mass``. Reported surface rates are
converted back the same way, so they do not depend on how the fluid compresses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from runsim_adapters import cells
from runsim_adapters.deck import DeckCase, DeckError
from runsim_adapters.opendarts.common import FIRST_DT, OBL_POINTS, Bundle, State
from runsim_adapters.schedule import Control

MW_W, MW_O = 18.0, 120.0  # kg/kmol: only the molar densities matter, the flash is immiscible
Z_EPS = 1e-9
STREAM_EPS = 1e-6  # injected water keeps this much oil component: a stream on the OBL axis limit does not converge


def build(case: DeckCase, controls: list[Control], work: Path) -> Bundle:
    g = case.grid
    nx, ny, nz = g.dims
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
    pref_w, bw, cw, muw, vw = case.pvtw
    pref_o, bo, co, muo, vo = case.pvcdo
    if vw or vo:
        raise DeckError(
            "viscosibility (PVTW/PVCDO item 5) is not supported by the open-darts adapter"
        )
    rho_o_sc, rho_w_sc, _ = case.density
    swof = case.swof
    sw_tab = swof[:, 0]

    # everything above is checked without open-darts; from here on the library is needed
    from darts.models.darts_model import DartsModel
    from darts.physics.properties.basic import ConstFunc, RockCompactionEvaluator
    from darts.physics.properties.flash import ConstantK
    from darts.physics.super.physics import Compositional
    from darts.physics.super.property_container import PropertyContainer
    from darts.reservoirs.cpg_reservoir import CPG_Reservoir

    class PvtDensity:
        """Eclipse's PVTW / PVCDO law: rho = rho_sc / B,  B = Bref / (1 + X + X^2/2),  X = c (p - pref)."""

        def __init__(self, rho_sc, bref, c, pref):
            self.rho_sc, self.bref, self.c, self.pref = rho_sc, bref, c, pref

        def evaluate(self, pressure, temperature=None, x=None):
            xx = self.c * (pressure - self.pref)
            return self.rho_sc / self.bref * (1.0 + xx + 0.5 * xx * xx)

    class TabKrW:
        def evaluate(self, sat):
            return float(np.interp(sat, sw_tab, swof[:, 1]))

    class TabKrO:
        def evaluate(self, sat):  # open-darts hands each phase its own saturation
            return float(np.interp(1.0 - sat, sw_tab, swof[:, 2]))

    class TabPc:
        """open-darts' state pressure is the water pressure; the oil phase sits at p - pc[1], so give -Pc(ow)."""

        def evaluate(self, sat):
            return np.array([0.0, -float(np.interp(sat[0], sw_tab, swof[:, 3]))])

    has_pc = bool(np.any(swof[:, 3] != 0.0))
    dens_w, dens_o = PvtDensity(rho_w_sc, bw, cw, pref_w), PvtDensity(rho_o_sc, bo, co, pref_o)

    inj_limits = [c.limit for c in controls if c.injector and c.mode != "BHP"]
    prod_bhps = [c.target if c.mode == "BHP" else c.limit for c in controls if not c.injector]
    p_hi = float(
        max(
            [case.pressure.max()]
            + [c.target for c in controls if c.injector and c.mode == "BHP"]
            + [min(x, 2.0 * case.pressure.max()) for x in inj_limits]
        )
        * 1.05
        + 5.0
    )
    p_lo = float(min([case.pressure.min()] + prod_bhps) * 0.9 - 5.0)
    p_lo = max(p_lo, 1.0)

    def z_from_sw(sw, p):
        nw, no = sw * dens_w.evaluate(p) / MW_W, (1.0 - sw) * dens_o.evaluate(p) / MW_O
        return nw / (nw + no)

    class Model(DartsModel):
        def __init__(self):
            super().__init__()
            self.reservoir = CPG_Reservoir(self.timer, arrays=arrays)
            self.set_physics()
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
                for c, wi in zip(well.connections, wis[name]):
                    self.reservoir.add_perforation(
                        name,
                        cell_index=(c.i + 1, c.j + 1, c.k + 1),
                        well_index=float(wi / cells.CF_TO_SI),
                        well_indexD=0.0,
                    )

        def set_physics(self):
            comps, phases = ["w", "o"], ["wat", "oil"]
            self.physics = Compositional(
                comps,
                phases,
                self.timer,
                n_points=OBL_POINTS,
                min_p=p_lo,
                max_p=p_hi,
                min_z=Z_EPS,
                max_z=1.0 - Z_EPS,
                cache=False,
            )
            pc = PropertyContainer(
                phases_name=phases,
                components_name=comps,
                Mw=[MW_W, MW_O],
                min_z=Z_EPS / 10,
                temperature=300.0,
            )
            pc.flash_ev = ConstantK(2, [1e5, 1e-5])
            pc.density_ev = {"wat": dens_w, "oil": dens_o}
            pc.viscosity_ev = {"wat": ConstFunc(muw), "oil": ConstFunc(muo)}
            pc.rel_perm_ev = {"wat": TabKrW(), "oil": TabKrO()}
            if has_pc:
                pc.capillary_pressure_ev = TabPc()
            pc.rock_compr_ev = RockCompactionEvaluator(pref=case.rock[0], compres=case.rock[1])
            self.physics.add_property_region(pc, 0)

        def set_initial_conditions(self):
            n = self.reservoir.mesh.n_blocks
            nres = self.reservoir.mesh.n_res_blocks
            # the reservoir blocks are the active cells in natural order; wells come after them
            act = np.flatnonzero(g.actnum)
            p0 = np.full(n, float(case.pressure[act].mean()))
            z0 = np.full(n, z_from_sw(float(case.swat[act].mean()), p0[0]))
            p0[:nres] = case.pressure[act]
            z0[:nres] = [z_from_sw(s, p) for s, p in zip(case.swat[act], case.pressure[act])]
            if has_pc:  # PRESSURE is the oil pressure; the state variable is the water pressure
                p0[:nres] -= np.interp(case.swat[act], sw_tab, swof[:, 3])
            self.initial_values = {"pressure": p0, "w": z0}
            super().set_initial_conditions()

        def set_well_controls(self):
            for w in self.reservoir.wells:
                _apply(self.physics, w, None, case)

        def save_data_to_h5(self, kind):  # results are read from memory
            return

    def read_state(model) -> State:
        eng = model.physics.engine
        nres = model.reservoir.mesh.n_res_blocks
        nv = model.physics.n_vars
        x = np.array(eng.X, copy=False)
        p_w = x[0 : nres * nv : nv].copy()
        z = x[1 : nres * nv : nv].copy()
        pw = np.maximum(p_w, 1e-6)
        rho_w = dens_w.evaluate(pw)
        rho_o = dens_o.evaluate(pw)
        vw, vo = z / (rho_w / MW_W), (1.0 - z) / (rho_o / MW_O)
        sw = vw / (vw + vo)
        return State((p_w + np.interp(sw, swof[:, 0], swof[:, 3])) * 1e5, sw)  # oil pressure, Pa

    def well_rates(data: dict, name: str, rows: slice, dts: np.ndarray, span: float) -> dict:
        def avg(key: str) -> float:
            return float((np.abs(data[f"{name} : {key}"][rows]) * dts).sum() / span)

        return {
            "bhp": float((data[f"{name} : BHP (bar)"][rows] * dts).sum() / span),
            "qw": avg("c 0 rate (Kmol/day)") * MW_W / rho_w_sc,
            "qo": avg("c 1 rate (Kmol/day)") * MW_O / rho_o_sc,
            "qg": 0.0,
        }

    return Bundle(
        Model,
        corners,
        lambda physics, well, ctl: _apply(physics, well, ctl, case),
        read_state,
        well_rates,
    )


def _apply(physics, well, ctl: Control | None, case: DeckCase) -> None:
    """Set a well's control and constraint from a deck control (None = shut)."""
    rho_o_sc, rho_w_sc, _ = case.density
    stream = [1.0 - STREAM_EPS]
    injector = well.name in _injectors(case)
    if ctl is None or ctl.status != "OPEN":
        well.control = (
            physics.new_rate_inj(0.0, stream, 0) if injector else physics.new_rate_prod(0.0, 1)
        )
        return
    if injector:
        if ctl.mode == "RATE":
            well.control = physics.new_rate_inj(ctl.target * rho_w_sc / MW_W, stream, 0)
            well.constraint = physics.new_bhp_inj(ctl.limit, stream)
        else:
            well.control = physics.new_bhp_inj(ctl.target, stream)
    else:
        if ctl.mode == "BHP":
            well.control = physics.new_bhp_prod(ctl.target)
        elif ctl.mode == "ORAT":
            well.control = physics.new_rate_prod(ctl.target * rho_o_sc / MW_O, 1)
            well.constraint = physics.new_bhp_prod(ctl.limit)
        else:
            raise DeckError(
                f"WCONPROD: control mode {ctl.mode} is not supported by the open-darts adapter (ORAT or BHP)"
            )


def _injectors(case: DeckCase) -> set[str]:
    return {e.well for e in case.events if e.keyword == "WCONINJE"}
